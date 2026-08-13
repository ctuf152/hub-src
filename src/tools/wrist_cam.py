"""
腕上 UVC 相机单例（Eye-in-Hand，仅用于精抓像素对心）。

职责:
  - 打开普通 UVC RGB 相机（cv2.VideoCapture）
  - 提供单帧抓取（含缓冲区排空，保证拿到最新帧）
  - 提供杯心像素检测（复用 YOLO detect_cups）

设计说明:
  - 不做内参标定、不做手眼标定：伺服只在像素域比对目标点 (u0,v0)，
    像素→base 方向映射由方向标定脚本单独确认。
"""

import logging
import threading
from typing import Any

import numpy as np

from . import WRIST_CAM_HEIGHT, WRIST_CAM_INDEX, WRIST_CAM_WIDTH, mcp

logger = logging.getLogger(__name__)

_camera: "WristCamera | None" = None
_lock = threading.Lock()


class WristCamera:
    """UVC 腕相机封装：打开 + 抓最新帧。"""

    def __init__(self, index: int = WRIST_CAM_INDEX,
                 width: int = WRIST_CAM_WIDTH, height: int = WRIST_CAM_HEIGHT):
        import cv2

        self.index = index
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开腕相机 /dev/video{index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # 缓冲区设 1，尽量减少旧帧堆积
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info("WristCamera started: /dev/video%d %dx%d", index, self.width, self.height)

    def capture(self, flush: int = 4) -> np.ndarray:
        """抓取一帧最新 BGR 图。

        flush: 先连读几帧排空驱动缓冲，避免拿到伺服移动前的旧帧。
               视觉伺服"每步重拍"依赖这一点，不能省。
        """
        frame = None
        for _ in range(max(1, flush)):
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError("腕相机读帧失败")
        return frame

    def stop(self) -> None:
        self.cap.release()
        logger.info("WristCamera released.")


def get_wrist_camera() -> WristCamera:
    """返回腕相机单例，首次调用时打开设备。"""
    global _camera
    with _lock:
        if _camera is None:
            _camera = WristCamera()
        return _camera


def detect_cup_center(image: np.ndarray, conf: float | None = None) -> dict[str, Any] | None:
    """在腕相机图像中检测杯心像素，返回置信度最高的一个。

    复用 YOLO detect_cups。标定目标像素 (u0,v0) 和伺服实时检测
    必须用同一个检测器，保证"杯心"定义一致。

    Returns:
        {center:[u,v], conf, bbox} 或 None（未检测到）
    """
    from . import YOLO_CONF
    from .detector import detect_cups

    dets = detect_cups(image, conf=conf if conf is not None else YOLO_CONF)
    if not dets:
        return None
    d = dets[0]
    return {"center": d["center"], "conf": d["conf"], "bbox": d["bbox"]}


def detect_cup_pixel_median(n: int = 5, min_valid: int = 3) -> tuple[float, float] | None:
    """连拍 n 帧检测杯心，取像素坐标中位数（抗单帧抖动/漏检）。

    有效帧不足 min_valid 时返回 None（视为检测失败，调用方应保持不动）。
    """
    cam = get_wrist_camera()
    us, vs = [], []
    for _ in range(n):
        det = detect_cup_center(cam.capture(flush=2))
        if det is not None:
            us.append(det["center"][0])
            vs.append(det["center"][1])
    if len(us) < min_valid:
        return None
    return float(np.median(us)), float(np.median(vs))


@mcp.tool(
    name="wrist_detect_cup",
    description=(
        "用腕上相机（Eye-in-Hand）拍一帧并检测杯子，返回杯心像素坐标 (u,v)。"
        "用于精抓阶段的像素对心伺服。未检测到时 count=0。"
    ),
)
def wrist_detect_cup() -> dict[str, Any]:
    cam = get_wrist_camera()
    img = cam.capture()
    det = detect_cup_center(img)
    if det is None:
        return {"success": True, "count": 0, "image_size": [cam.width, cam.height]}
    return {
        "success": True,
        "count": 1,
        "center": det["center"],
        "conf": det["conf"],
        "bbox": det["bbox"],
        "image_size": [cam.width, cam.height],
    }


@mcp.tool(
    name="wrist_servo_align",
    description=(
        "腕相机像素伺服对心（Eye-in-Hand 闭环，单独测试用）。"
        "前提：末端已在观察位、已完成 calibrate_wrist_jacobian 和 calibrate_align_target。"
        "循环把杯心像素调回完美示范目标 (u0,v0)，返回迭代历史与最终误差。"
        "正常抓取用 pick_cup 一键完成，本工具用于单独验证伺服收敛。"
    ),
)
def wrist_servo_align() -> dict[str, Any]:
    from .wrist_servo import servo_align

    return servo_align()
