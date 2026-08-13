"""
YOLOv8n 目标检测器封装。

职责:
  - 加载 YOLOv8n 模型（单例，避免重复加载）
  - 对彩色图做推理，返回检测框
  - 提供纸杯专用过滤（COCO "cup" 类别）
"""

import logging
from typing import Any

import numpy as np

from . import CUP_CLASS_ID, YOLO_CONF, YOLO_MODEL_PATH

logger = logging.getLogger(__name__)

_model = None


def get_detector():
    """返回 YOLO 模型单例，首次调用时加载权重。"""
    global _model
    if _model is None:
        from ultralytics import YOLO

        logger.info("Loading YOLO model: %s", YOLO_MODEL_PATH)
        _model = YOLO(YOLO_MODEL_PATH)
        logger.info("YOLO model ready.")
    return _model


def detect(image: np.ndarray, class_id: int | None = None, conf: float = YOLO_CONF) -> list[dict[str, Any]]:
    """对图像做检测，返回检测框列表。

    Args:
        image: BGR 彩色图 ndarray
        class_id: 只保留该 COCO 类别；None 表示全部类别
        conf: 置信度阈值

    Returns:
        [{class_id, class_name, conf, bbox:[x1,y1,x2,y2], center:[u,v]}] 按置信度降序
    """
    model = get_detector()
    results = model.predict(image, conf=conf, verbose=False)

    detections: list[dict[str, Any]] = []
    for r in results:
        names = r.names
        for box in r.boxes:
            cid = int(box.cls[0])
            if class_id is not None and cid != class_id:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            detections.append({
                "class_id": cid,
                "class_name": names.get(cid, str(cid)),
                "conf": round(float(box.conf[0]), 3),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "center": [round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)],
            })

    detections.sort(key=lambda d: d["conf"], reverse=True)
    return detections


def resolve_class_id(name: str) -> int | None:
    """把类别名解析成 COCO class_id；未找到返回 None。大小写不敏感。"""
    if not name:
        return None
    model = get_detector()
    target = name.strip().lower()
    for cid, cname in model.names.items():
        if cname.lower() == target:
            return int(cid)
    return None


def class_names() -> list[str]:
    """返回模型支持的全部类别名。"""
    return list(get_detector().names.values())


def detect_cups(image: np.ndarray, conf: float = YOLO_CONF) -> list[dict[str, Any]]:
    """只检测纸杯（COCO cup 类别）。"""
    return detect(image, class_id=CUP_CLASS_ID, conf=conf)


def detect_color_marker(
    image: np.ndarray,
    hsv_low: tuple[int, int, int],
    hsv_high: tuple[int, int, int],
    min_area: int = 50,
) -> dict[str, Any] | None:
    """用 HSV 颜色分割检测夹爪上的彩色标记点，返回最大连通块中心。

    Args:
        image: BGR 彩色图
        hsv_low / hsv_high: HSV 阈值下/上界
        min_area: 最小面积（像素），过滤噪点

    Returns:
        {center:[u,v], area, radius} 或 None（未找到）
    """
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_low, dtype=np.uint8), np.array(hsv_high, dtype=np.uint8))
    # 形态学去噪
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < min_area:
        return None
    (cx, cy), radius = cv2.minEnclosingCircle(largest)
    return {
        "center": [round(float(cx), 1), round(float(cy), 1)],
        "area": round(float(area), 1),
        "radius": round(float(radius), 1),
    }
