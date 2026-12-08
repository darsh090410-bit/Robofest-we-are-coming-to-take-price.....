from dataclasses import dataclass
import sys
import time
import cv2
import numpy as np
import serial

try:
    from pupil_apriltags import Detector as AprilTagDetector
except ImportError:
    AprilTagDetector = None


@dataclass
class VisionConfig:
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    fps: int = 30

    serial_port: str = "/dev/ttyUSB0"
    baud_rate: int = 115200
    serial_timeout_s: float = 0.05

    min_arrow_area: int = 1200
    max_arrow_area_ratio: float = 0.45
    arrow_tip_axis_ratio: float = 1.15

    bridge_roi_top_ratio: float = 0.45
    bridge_min_area: int = 4000
    bridge_deadband: float = 0.06

    command_resend_interval_s: float = 0.25
    show_preview: bool = True


class PiVisionBrain:
    def __init__(self, cfg: VisionConfig):
        self.cfg = cfg
        self.cap = self._init_camera()
        self.ser = self._init_serial()

        self.qr_detector = cv2.QRCodeDetector()
        self.at_detector = (
            AprilTagDetector(
                families="tag36h11",
                nthreads=2,
                quad_decimate=1.0,
                quad_sigma=0.0,
                refine_edges=1,
                decode_sharpening=0.25,
            )
            if AprilTagDetector is not None
            else None
        )

        self.last_sent_cmd: str | None = None
        self.last_sent_time: float = 0.0

    def _init_camera(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.cfg.camera_index, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open USB camera at index {self.cfg.camera_index}")

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.frame_height)
        cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        time.sleep(0.5)
        return cap

    def _init_serial(self) -> serial.Serial:
        ser = serial.Serial(
            port=self.cfg.serial_port,
            baudrate=self.cfg.baud_rate,
            timeout=self.cfg.serial_timeout_s,
            write_timeout=0.5,
        )
        time.sleep(1.5)
        ser.reset_input_buffer()
        ser.reset_output_buffer()
        return ser

    def send_command(self, cmd: str, force: bool = False) -> None:
        now = time.monotonic()
        should_send = (
            force
            or cmd != self.last_sent_cmd
            or (now - self.last_sent_time) >= self.cfg.command_resend_interval_s
        )
        if should_send and self.ser and self.ser.is_open:
            try:
                self.ser.write((cmd + "\n").encode("utf-8"))
                self.ser.flush()
                if cmd != self.last_sent_cmd:
                    print(f"[PI -> ESP32] {cmd}")
                self.last_sent_cmd = cmd
                self.last_sent_time = now
            except serial.SerialException as exc:
                print(f"[SERIAL ERROR] {exc}")

    def drain_esp32_logs(self) -> None:
        if not self.ser or not self.ser.is_open:
            return
        try:
            while self.ser.in_waiting > 0:
                line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                if line:
                    print(f"[ESP32] {line}")
        except serial.SerialException:
            pass

    def detect_destination(self, gray: np.ndarray, frame: np.ndarray) -> str | None:
        try:
            data, _, _ = self.qr_detector.detectAndDecode(frame)
            if data and data.strip():
                return f"QR:{data.strip()}"
        except cv2.error:
            pass

        if self.at_detector is not None:
            tags = self.at_detector.detect(gray)
            if tags:
                return f"TAG:{tags[0].tag_id}"

        return None

    def detect_arrow(self, gray: np.ndarray) -> tuple[str | None, np.ndarray | None]:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11,
            2,
        )
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape
        max_area = w * h * self.cfg.max_arrow_area_ratio

        best_dir: str | None = None
        best_cnt: np.ndarray | None = None
        best_area: float = 0.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.cfg.min_arrow_area or area > max_area:
                continue

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            if not (5 <= len(approx) <= 9):
                continue

            _, _, bw, bh = cv2.boundingRect(approx)
            if bh <= 0:
                continue
            aspect = bw / float(bh)
            if not (0.4 <= aspect <= 2.8):
                continue

            moments = cv2.moments(cnt)
            if moments["m00"] == 0:
                continue

            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]

            pts = approx.reshape(-1, 2).astype(np.float32)
            dists = np.linalg.norm(pts - np.array([cx, cy], dtype=np.float32), axis=1)
            tip = pts[int(np.argmax(dists))]

            dx = float(tip[0] - cx)
            dy = float(tip[1] - cy)

            direction: str | None = None
            if abs(dx) > abs(dy) * self.cfg.arrow_tip_axis_ratio:
                direction = "RIGHT" if dx > 0 else "LEFT"
            elif dy < 0 and abs(dy) >= abs(dx) * 0.85:
                direction = "STRAIGHT"

            if direction is not None and area > best_area:
                best_area = area
                best_dir = direction
                best_cnt = approx

        return best_dir, best_cnt

    def detect_bridge_offset(self, gray: np.ndarray) -> float | None:
        h, w = gray.shape
        y_start = int(h * self.cfg.bridge_roi_top_ratio)
        roi = gray[y_start:h, :]

        _, mask = cv2.threshold(roi, 160, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < self.cfg.bridge_min_area:
            return None

        moments = cv2.moments(largest)
        if moments["m00"] == 0:
            return None

        strip_cx = moments["m10"] / moments["m00"]
        offset = (strip_cx - (w / 2.0)) / (w / 2.0)
        offset = float(np.clip(offset, -1.0, 1.0))

        if abs(offset) < self.cfg.bridge_deadband:
            return 0.0
        return offset

    def compute_command(
        self,
        destination: str | None,
        arrow: str | None,
        bridge_offset: float | None,
    ) -> str:
        if destination is not None:
            return "CMD:OFF"
        if arrow == "LEFT":
            return "CMD:LEFT"
        if arrow == "RIGHT":
            return "CMD:RIGHT"
        if arrow == "STRAIGHT":
            return "CMD:STRAIGHT"
        if bridge_offset is not None:
            return f"CMD:BRIDGE:{bridge_offset:+.2f}"
        return "CMD:FORWARD"

    def run(self) -> None:
        print("AI Homo-Bot Pi 4 Vision Brain started. Press 'q' in preview window to quit.")
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    self.send_command("CMD:STOP")
                    self.drain_esp32_logs()
                    continue

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                destination = self.detect_destination(gray, frame)
                arrow, arrow_cnt = (None, None)
                bridge_offset: float | None = None

                if destination is None:
                    arrow, arrow_cnt = self.detect_arrow(gray)
                    bridge_offset = self.detect_bridge_offset(gray)

                cmd = self.compute_command(destination, arrow, bridge_offset)
                self.send_command(cmd)
                self.drain_esp32_logs()

                if self.cfg.show_preview:
                    vis = frame.copy()
                    if arrow_cnt is not None:
                        cv2.drawContours(vis, [arrow_cnt], -1, (0, 255, 0), 2)
                    status_text = destination if destination else cmd
                    cv2.putText(
                        vis,
                        f"STATE: {status_text}",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 255, 255),
                        2,
                    )
                    cv2.imshow("AI Homo-Bot USB Camera", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        self.send_command("CMD:STOP", force=True)
                        break

                if cmd == "CMD:OFF":
                    print("Destination QR/AprilTag reached — destination shutdown command sent.")
                    break

        except KeyboardInterrupt:
            self.send_command("CMD:STOP", force=True)
        finally:
            if self.cap and self.cap.isOpened():
                self.cap.release()
            if self.cfg.show_preview:
                cv2.destroyAllWindows()
            if self.ser and self.ser.is_open:
                self.ser.close()


if __name__ == "__main__":
    try:
        PiVisionBrain(VisionConfig()).run()
    except Exception as exc:
        print(f"[FATAL] {exc}", file=sys.stderr)
        sys.exit(1)
