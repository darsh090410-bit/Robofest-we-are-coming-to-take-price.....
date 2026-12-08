from dataclasses import dataclass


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
