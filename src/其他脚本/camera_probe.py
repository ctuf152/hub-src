#!/usr/bin/env python
"""
USB RGB 相机检测 / 预览程序（Linux/Windows，独立脚本，不依赖 mcp）。

用途:
  1. 枚举本机可用的 USB 相机（OpenCV 整数索引 0..6）
  2. 实时预览每个相机画面，用于目视确认「哪个 index 是全局相机、哪个是腕部相机」
  3. 确认后把索引填回 tools/__init__.py 的 GLOBAL_CAM_INDEX / WRIST_CAM_INDEX

用法:
    conda activate lerobotEnv
    cd So101-cupGrap/src
    python camera_probe.py           # 从检测到的第一个相机开始预览
    python camera_probe.py 1         # 从指定索引开始预览

操作键:
    n       切换到下一个相机索引
    p       打印当前索引 + 分辨率
    q / ESC 退出
"""

import sys

import cv2

MAX_INDEX = 6
WIDTH, HEIGHT = 640, 480
WINDOW = "camera_probe"


def camera_backend() -> int:
    """按平台返回相机后端：Windows 用 DirectShow，其余（Linux）用 V4L2。"""
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_V4L2


def open_cap(index: int):
    cap = cv2.VideoCapture(index, camera_backend())
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    if sys.platform == "win32":
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def enumerate_cameras() -> list[tuple[int, int, int]]:
    """返回能打开的相机列表 [(index, width, height), ...]（用完即释放）。"""
    found = []
    for i in range(MAX_INDEX + 1):
        cap = open_cap(i)
        if cap is not None:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            found.append((i, w, h))
            cap.release()
    return found


def main() -> None:
    cams = enumerate_cameras()
    print("=== 检测到的 USB 相机 ===")
    if not cams:
        print("[!] 未检测到任何相机，请检查 USB 连接后重试。")
        return
    for i, w, h in cams:
        print(f"  index={i}  {w}x{h}")
    print("=========================")

    indices = [c[0] for c in cams]
    index = int(sys.argv[1]) if len(sys.argv) > 1 else indices[0]
    cap = open_cap(index)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    print(f"[i] 当前预览 index={index}  [n]下一个 [p]打印 [q]退出")

    while True:
        if cap is None or not cap.isOpened():
            frame = None
        else:
            ok, frame = cap.read()
            if not ok:
                frame = None

        if frame is not None:
            cv2.putText(frame, f"index={index}  [n]next [p]print [q]quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("n"):
            if cap is not None:
                cap.release()
            nxt = indices[(indices.index(index) + 1) % len(indices)] if index in indices else indices[0]
            index = nxt
            cap = open_cap(index)
            print(f"[i] 切换到 index={index} ({'OK' if cap else '打不开'})")
        elif key == ord("p"):
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap else 0
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap else 0
            print(f"[p] 当前 index={index} {w}x{h}")

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
