"""
USB RGB 相机封装（全局 Eye-to-Hand + 腕部 Eye-in-Hand，均用 OpenCV VideoCapture）。

与旧 camera.py（RealSense 深度）和 wrist_cam.py（YOLO 像素伺服）解耦：
本模块只做「打开相机 + 抓最新帧 + 存图」，不依赖 pyrealsense2 / ultralytics。

用途：
  1. Agent 观察：capture_image 抓帧存 jpg 返回路径
  2. 后续 smolvla 推理：get_global_camera()/get_wrist_camera().capture() 直接取帧
"""

import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import (
    GLOBAL_CAM_EXPOSURE,
    GLOBAL_CAM_HEIGHT,
    GLOBAL_CAM_INDEX,
    GLOBAL_CAM_WIDTH,
    WRIST_CAM_EXPOSURE,
    WRIST_CAM_HEIGHT,
    WRIST_CAM_INDEX,
    WRIST_CAM_WIDTH,
    mcp,
)

logger = logging.getLogger(__name__)

# 存图目录：So101-cupGrap/data/captures/
CAPTURE_DIR = Path(__file__).parent.parent.parent / "data" / "captures"

_cameras: dict[str, "USBCamera"] = {}
_lock = threading.Lock()

# 预热：打开相机后连读若干帧并间隔等待，让自动曝光收敛，避免首帧过曝/欠曝
WARMUP_FRAMES = 12
WARMUP_DELAY_S = 0.05


class USBCamera:
    """单个 USB RGB 相机：打开 + 抓最新帧。"""

    def __init__(self, name: str, index: int | str, width: int, height: int, exposure: int = -1):
        self.name = name
        self.index = index
        # Windows 用 DirectShow，Linux 用 V4L2（CAP_PROP_BUFFERSIZE 仅 Windows 支持）
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f"无法打开相机 {name} (index={index})")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if os.name == "nt":
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if exposure >= 0:
            # 手动曝光：DSHOW 下 CAP_PROP_EXPOSURE 取负值(log2 秒)，越小越暗
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # 预热自动曝光：连读若干帧并间隔等待，避免首帧过曝/欠曝
        for _ in range(WARMUP_FRAMES):
            self.cap.read()
            time.sleep(WARMUP_DELAY_S)
        logger.info(
            "USB camera '%s' started: index=%s %dx%d exposure=%s",
            name, index, self.width, self.height,
            "manual" if exposure >= 0 else "auto",
        )

    def capture(self, flush: int = 3, delay: float = 0.0) -> np.ndarray:
        """抓一帧最新 BGR 图。

        flush: 先连读几帧排空驱动缓冲，避免拿到旧帧。
        delay: 帧间等待秒数；>0 时让相机真正产出新帧，更彻底地丢弃缓冲旧帧
               （适合隔一段时间才抓一次的 capture_image；VLA 连续推理传默认即可）。
        """
        frame = None
        for i in range(max(1, flush)):
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError(f"相机 {self.name} 读帧失败")
            if delay > 0 and i < flush - 1:
                time.sleep(delay)
        return frame

    def stop(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass
        logger.info("USB camera '%s' released", self.name)


def _get_camera(name: str, index: int | str, width: int, height: int, exposure: int = -1) -> "USBCamera":
    with _lock:
        if name not in _cameras:
            _cameras[name] = USBCamera(name, index, width, height, exposure)
        return _cameras[name]


def get_global_camera() -> "USBCamera":
    """全局相机单例（Eye-to-Hand，固定安装）。"""
    return _get_camera(
        "global", GLOBAL_CAM_INDEX, GLOBAL_CAM_WIDTH, GLOBAL_CAM_HEIGHT, GLOBAL_CAM_EXPOSURE
    )


def get_wrist_camera() -> "USBCamera":
    """腕部相机单例（Eye-in-Hand，装在夹爪上）。"""
    return _get_camera(
        "wrist", WRIST_CAM_INDEX, WRIST_CAM_WIDTH, WRIST_CAM_HEIGHT, WRIST_CAM_EXPOSURE
    )


@mcp.tool(
    name="capture_image",
    description=(
        "从指定相机抓一帧并保存为 jpg，返回保存路径与图像尺寸。"
        "camera: 'global'（全局/固定相机）或 'wrist'（腕部/夹爪相机）。"
        "用于让 Agent 观察当前画面，或验证相机是否正常出图。"
    ),
)
def capture_image(camera: str = "global") -> dict[str, Any]:
    cam = get_global_camera() if camera == "global" else get_wrist_camera()
    # 偶发抓图：多读几帧并隔帧等待，排空 V4L2 缓冲拿到最新帧，避免返回旧画面
    img = cam.capture(flush=10, delay=0.03)
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = CAPTURE_DIR / f"{camera}_{ts}.jpg"
    # 用 imencode + tofile 写盘：避免 cv2.imwrite 在中文路径下写失败的问题
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise RuntimeError(f"图像编码失败: {path}")
    buf.tofile(str(path))
    return {
        "success": True,
        "camera": cam.name,
        "index": cam.index,
        "width": cam.width,
        "height": cam.height,
        "path": str(path),
    }
