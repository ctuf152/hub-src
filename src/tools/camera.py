"""
Intel RealSense 深度相机单例（Eye-to-Hand 固定安装）。

职责:
  - 打开 RGB + Depth 数据流，并把深度对齐到彩色帧
  - 提供彩色图(BGR)、深度帧、相机内参
  - 提供像素 → 相机坐标系三维点的去投影（deprojection）

坐标系约定（RealSense 彩色相机系，单位: 米）:
  X 向右, Y 向下, Z 向前(指向被摄物体)
"""

import logging
import threading

import numpy as np

from . import RS_FPS, RS_HEIGHT, RS_WIDTH

logger = logging.getLogger(__name__)

_camera: "RealSenseCamera | None" = None
_lock = threading.Lock()


class RealSenseCamera:
    """RealSense 相机封装：RGB + 对齐深度 + 内参 + 去投影。"""

    def __init__(self, width: int = RS_WIDTH, height: int = RS_HEIGHT, fps: int = RS_FPS):
        import pyrealsense2 as rs

        self._rs = rs
        self.width = width
        self.height = height
        self.fps = fps

        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

        profile = self.pipeline.start(config)

        # 深度对齐到彩色帧，保证像素 (u,v) 在 RGB 和深度上一致
        self.align = rs.align(rs.stream.color)

        # 读取彩色相机内参（fx, fy, cx, cy）
        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        self.intrinsics = color_stream.get_intrinsics()

        # 深度单位（米/刻度），z16 通常 0.001 m
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()

        logger.info(
            "RealSense started %dx%d@%d, fx=%.1f fy=%.1f cx=%.1f cy=%.1f depth_scale=%.4f",
            width, height, fps,
            self.intrinsics.fx, self.intrinsics.fy,
            self.intrinsics.ppx, self.intrinsics.ppy, self.depth_scale,
        )

    def capture(self, warmup: int = 5) -> tuple[np.ndarray, "object"]:
        """抓取一帧对齐后的 (彩色BGR ndarray, 深度frame)。

        warmup: 丢弃前几帧让自动曝光稳定。
        """
        frames = None
        for _ in range(max(1, warmup)):
            frames = self.pipeline.wait_for_frames()
            frames = self.align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("RealSense 未获取到有效帧")
        color_img = np.asarray(color_frame.get_data())
        return color_img, depth_frame

    def get_depth_m(self, depth_frame, u: int, v: int, window: int = 5) -> float:
        """获取像素 (u,v) 处的深度（米）。

        取 window×window 邻域内的有效深度中位数，抗噪声/空洞。
        """
        u, v = int(round(u)), int(round(v))
        half = window // 2
        vals = []
        for du in range(-half, half + 1):
            for dv in range(-half, half + 1):
                uu, vv = u + du, v + dv
                if 0 <= uu < self.width and 0 <= vv < self.height:
                    d = depth_frame.get_distance(uu, vv)
                    if d > 0:
                        vals.append(d)
        if not vals:
            return 0.0
        return float(np.median(vals))

    def deproject(self, u: float, v: float, depth_m: float) -> tuple[float, float, float]:
        """把像素坐标 + 深度 转成相机坐标系三维点（米）。

        使用 RealSense 内参做标准针孔去投影:
            X = (u - cx) * Z / fx
            Y = (v - cy) * Z / fy
            Z = depth_m
        """
        point = self._rs.rs2_deproject_pixel_to_point(
            self.intrinsics, [float(u), float(v)], float(depth_m)
        )
        return float(point[0]), float(point[1]), float(point[2])

    def intrinsics_dict(self) -> dict:
        return {
            "fx": round(self.intrinsics.fx, 2),
            "fy": round(self.intrinsics.fy, 2),
            "cx": round(self.intrinsics.ppx, 2),
            "cy": round(self.intrinsics.ppy, 2),
            "width": self.width,
            "height": self.height,
        }

    def stop(self) -> None:
        try:
            self.pipeline.stop()
        except Exception as e:
            logger.warning("停止 RealSense 出错: %s", e)


def get_camera() -> RealSenseCamera:
    """返回相机单例，首次调用时启动数据流。"""
    global _camera
    if _camera is not None:
        return _camera
    with _lock:
        if _camera is None:
            _camera = RealSenseCamera()
        return _camera


def close_camera() -> bool:
    """关闭相机。返回是否执行了关闭。"""
    global _camera
    with _lock:
        if _camera is None:
            return False
        _camera.stop()
        _camera = None
    return True
