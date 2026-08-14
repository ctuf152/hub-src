#!/usr/bin/env python
"""
腕相机预览 / 验证脚本（视觉伺服第一步）。

用途:
  1. 确认腕相机能被 OpenCV 打开（UVC），找到正确的设备索引
  2. 实时显示画面 + YOLO 杯心检测框和中心点
  3. 目视确认杯心检测是否稳定，为后续像素对心伺服打基础

用法:
    conda activate lerobotEnv
    cd ~/python_pjk/robotArm/src
    python wrist_cam_preview.py            # 用 __init__.py 里的 WRIST_CAM_INDEX
    python wrist_cam_preview.py 6          # 指定设备索引 /dev/video6

接线说明:
    深度/普通相机各自占用的 /dev/videoN 范围在 tools/__init__.py 里手动填写：
    DEPTH_CAM_PORT_RANGE / WRIST_CAM_PORT_RANGE。
    按 n 试探只在普通相机范围内循环，不会撞到深度相机的流。

操作键:
    n        切换到普通相机范围内的下一个设备索引（找不到画面时用）
    p        打印当前杯心像素坐标
    q / ESC  退出

确认成功标准:
    画面里纸杯被绿框框住，中心红点稳定落在杯心附近，索引即正确。
    （范围首个节点即默认 WRIST_CAM_INDEX，若非首个请调整范围顺序）
"""

import logging
import sys

import cv2

import tools  # noqa: F401
from tools import (
    WRIST_CAM_HEIGHT,
    WRIST_CAM_INDEX,
    WRIST_CAM_PORT_RANGE,
    WRIST_CAM_WIDTH,
)
from tools.wrist_cam import detect_cup_center

logging.basicConfig(level=logging.WARNING)

WINDOW = "Wrist Cam Preview"
# 试探范围：由 __init__.py 的普通相机端口范围生成，跳过深度相机占用的节点
PROBE_INDICES = list(range(WRIST_CAM_PORT_RANGE[0], WRIST_CAM_PORT_RANGE[1] + 1))


def open_cap(index: int):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WRIST_CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WRIST_CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def main():
    index = int(sys.argv[1]) if len(sys.argv) > 1 else WRIST_CAM_INDEX
    cap = open_cap(index)
    if cap is None:
        print(f"[!] 无法打开 /dev/video{index}，按 n 试探其他索引 {PROBE_INDICES}")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    last_center = None
    print(f"[i] 当前设备索引: {index}")

    while True:
        if cap is None or not cap.isOpened():
            frame = None
        else:
            ok, frame = cap.read()
            if not ok:
                frame = None

        if frame is not None:
            det = detect_cup_center(frame)
            if det is not None:
                u, v = det["center"]
                last_center = (u, v)
                x1, y1, x2, y2 = det["bbox"]
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.circle(frame, (int(u), int(v)), 5, (0, 0, 255), -1)
                cv2.putText(frame, f"cup ({u:.0f},{v:.0f}) conf={det['conf']:.2f}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "no cup", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(frame, f"video{index}  [n]next [p]print [q]quit",
                        (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 0), 1)
            cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("n"):
            if cap is not None:
                cap.release()
            # 在 PROBE_INDICES 里循环切到下一个候选索引
            if index in PROBE_INDICES:
                index = PROBE_INDICES[(PROBE_INDICES.index(index) + 1) % len(PROBE_INDICES)]
            else:
                index = PROBE_INDICES[0]
            cap = open_cap(index)
            print(f"[i] 切换到设备索引: {index} ({'OK' if cap else '打不开'})")
        elif key == ord("p"):
            print(f"[p] 杯心像素: {last_center}  (设备索引 {index})")

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
