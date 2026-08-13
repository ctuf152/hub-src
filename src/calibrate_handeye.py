#!/usr/bin/env python
"""
交互式手眼标定脚本（Eye-to-Hand, 3D-3D 点对齐）。

用法:
    conda activate lerobotEnv
    cd ~/python_pjk/robotArm/src
    python calibrate_handeye.py

界面:
    - 实时显示 RealSense 彩色画面
    - 顶部滑条可实时调整 HSV 阈值（找到能稳定框住夹爪标记的范围）
    - 画面上绿框标出当前检测到的标记点

操作键:
    [空格] / c   采集一组对应点（base 坐标 + camera 坐标）
    m            切换检测模式（HSV 颜色标记 / YOLO 物体检测，如 cup）
    t            切换机械臂扭矩（松开=可手动摆姿势 / 锁定）
    s            用已采集点求解 T_base_camera 并保存到 config/hand_eye.yaml
    r            清空已采集点
    d            删除最后一组采集点
    q / ESC      退出

标定步骤:
    1. 按 t 松开扭矩，用手把机械臂+夹爪标记摆到相机能看到的位置
    2. 调 HSV 滑条直到绿框稳定框住标记
    3. 按空格采集；换 ≥4 个差异较大的位置重复采集
    4. 按 s 求解，查看 RMSE（< 10mm 为好）
"""

import logging
import sys

import cv2
import numpy as np

import tools  # noqa: F401  确保包初始化
from tools import (
    FK_JOINT_NAMES,
    MARKER_HSV_HIGH,
    MARKER_HSV_LOW,
    MARKER_OFFSET,
)
from tools.calibration import save_hand_eye, umeyama_rigid
from tools.camera import RealSenseCamera
from tools.detector import detect_color_marker, detect as yolo_detect, resolve_class_id
from tools.kinematics import marker_position_base
from tools.robot import get_robot, disconnect_robot

logging.basicConfig(level=logging.WARNING)

WINDOW = "Hand-Eye Calibration"
MIN_POINTS = 4

# 检测模式
MODE_HSV = "HSV"
MODE_YOLO = "YOLO"
# YOLO 模式默认检测的物体类别（可改，如 "cup"、"bottle"）
YOLO_OBJECT = "cup"


def read_joint_angles(robot) -> list[float]:
    obs = robot.get_observation()
    return [round(float(obs.get(f"{j}.pos", 0.0)), 2) for j in FK_JOINT_NAMES]


def make_hsv_trackbars():
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 720)
    hl, sl, vl = MARKER_HSV_LOW
    hh, sh, vh = MARKER_HSV_HIGH
    cv2.createTrackbar("H_low", WINDOW, hl, 179, lambda x: None)
    cv2.createTrackbar("H_high", WINDOW, hh, 179, lambda x: None)
    cv2.createTrackbar("S_low", WINDOW, sl, 255, lambda x: None)
    cv2.createTrackbar("S_high", WINDOW, sh, 255, lambda x: None)
    cv2.createTrackbar("V_low", WINDOW, vl, 255, lambda x: None)
    cv2.createTrackbar("V_high", WINDOW, vh, 255, lambda x: None)


def read_hsv():
    hl = cv2.getTrackbarPos("H_low", WINDOW)
    hh = cv2.getTrackbarPos("H_high", WINDOW)
    sl = cv2.getTrackbarPos("S_low", WINDOW)
    sh = cv2.getTrackbarPos("S_high", WINDOW)
    vl = cv2.getTrackbarPos("V_low", WINDOW)
    vh = cv2.getTrackbarPos("V_high", WINDOW)
    return (hl, sl, vl), (hh, sh, vh)


# 常见颜色的 H 参考值（用于色相刻度条标注）
HUE_MARKS = [("R", 0), ("O", 15), ("Y", 28), ("G", 60),
             ("C", 90), ("B", 115), ("P", 145), ("R", 179)]


def draw_hue_bar(img, hsv_low, hsv_high):
    """在画面底部画一条 H 色相参考条：彩色渐变 + 颜色刻度 + 当前 H 区间指针。"""
    h, w = img.shape[:2]
    bar_h = 26
    y0 = h - bar_h - 60
    # 渐变色条：每列对应一个 H 值（满饱和满亮度）
    grad = np.zeros((bar_h, w, 3), dtype=np.uint8)
    for x in range(w):
        hue = int(x / w * 179)
        grad[:, x] = (hue, 255, 255)
    grad = cv2.cvtColor(grad, cv2.COLOR_HSV2BGR)
    img[y0:y0 + bar_h, 0:w] = grad

    # 颜色刻度标注（字母 + H 值）
    for label, hue in HUE_MARKS:
        x = int(hue / 179 * w)
        cv2.line(img, (x, y0), (x, y0 + bar_h), (0, 0, 0), 1)
        cv2.putText(img, f"{label}{hue}", (max(0, x - 12), y0 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # 当前 H_low / H_high 指针（红色竖线 + 半透明选中区）
    xl = int(hsv_low[0] / 179 * w)
    xh = int(hsv_high[0] / 179 * w)
    cv2.rectangle(img, (xl, y0), (xh, y0 + bar_h), (255, 255, 255), 2)
    cv2.putText(img, f"H:[{hsv_low[0]},{hsv_high[0]}]  S:[{hsv_low[1]},{hsv_high[1]}]  V:[{hsv_low[2]},{hsv_high[2]}]",
                (10, y0 + bar_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)


def detect_marker(mode, color_img, hsv_low, hsv_high):
    """按当前模式检测标记，统一返回 {center:[u,v], radius, area, label} 或 None。"""
    if mode == MODE_HSV:
        m = detect_color_marker(color_img, hsv_low, hsv_high)
        if m is not None:
            m["label"] = "hsv"
        return m
    # YOLO 模式：检测指定物体，取置信度最高的一个
    class_id = resolve_class_id(YOLO_OBJECT)
    dets = yolo_detect(color_img, class_id=class_id)
    if not dets:
        return None
    d = dets[0]
    x1, y1, x2, y2 = d["bbox"]
    return {
        "center": d["center"],
        "radius": max(4.0, min(x2 - x1, y2 - y1) / 2),
        "area": (x2 - x1) * (y2 - y1),
        "bbox": d["bbox"],
        "label": f"{d['class_name']} {d['conf']:.2f}",
    }


def draw_hud(img, marker, n_points, torque_on, base_xyz, cam_xyz, mode):
    h = img.shape[0]
    lines = [
        f"Points: {n_points}  (need >= {MIN_POINTS})   Mode: {mode}"
        + (f" ({YOLO_OBJECT})" if mode == MODE_YOLO else ""),
        f"Torque: {'ON (locked)' if torque_on else 'OFF (movable)'}",
        "[space]capture [m]mode [t]torque [s]solve [r]reset [d]del [q]quit",
    ]
    y = 24
    for t in lines:
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        y += 26

    if marker is not None:
        u, v = marker["center"]
        # YOLO 模式画 bbox，HSV 模式画圆
        if "bbox" in marker:
            x1, y1, x2, y2 = (int(b) for b in marker["bbox"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        else:
            r = int(marker["radius"])
            cv2.circle(img, (int(u), int(v)), r, (0, 255, 0), 2)
        cv2.circle(img, (int(u), int(v)), 3, (0, 0, 255), -1)
        info = f"{marker.get('label','')} uv=({u:.0f},{v:.0f}) area={marker['area']:.0f}"
        cv2.putText(img, info, (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    else:
        hint = "adjust HSV" if mode == MODE_HSV else f"no {YOLO_OBJECT} detected"
        cv2.putText(img, f"marker NOT found - {hint}", (10, h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    if base_xyz and cam_xyz:
        txt = f"base={base_xyz}  cam={cam_xyz}"
        cv2.putText(img, txt, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)


def main():
    print(__doc__)

    # 连接机械臂
    print("连接机械臂...")
    try:
        robot = get_robot()
    except Exception as e:
        print(f"[错误] 机械臂连接失败: {e}")
        print("请检查 /dev/robot_arm 是否存在、电源是否打开。")
        return 1

    # 连接相机
    print("启动 RealSense 相机...")
    try:
        cam = RealSenseCamera()
    except Exception as e:
        print(f"[错误] 相机启动失败: {e}")
        print("请检查 RealSense 是否插好（USB3）。")
        disconnect_robot()
        return 1

    make_hsv_trackbars()

    points: list[dict[str, list[float]]] = []
    torque_on = True
    mode = MODE_HSV

    try:
        while True:
            # 抓一帧（少量 warmup 保证实时）
            color_img, depth_frame = cam.capture(warmup=1)
            hsv_low, hsv_high = read_hsv()
            marker = detect_marker(mode, color_img, hsv_low, hsv_high)

            # 计算当前实时的 base / camera 坐标（仅用于 HUD 预览）
            base_xyz = cam_xyz = None
            joints = read_joint_angles(robot)
            base_xyz = list(marker_position_base(joints, MARKER_OFFSET))
            if marker is not None:
                u, v = marker["center"]
                d = cam.get_depth_m(depth_frame, u, v)
                if d > 0:
                    cam_xyz = [round(c, 4) for c in cam.deproject(u, v, d)]

            disp = color_img.copy()
            draw_hud(disp, marker, len(points), torque_on, base_xyz, cam_xyz, mode)
            # HSV 模式下叠加色相参考条 + 显示掩膜预览
            if mode == MODE_HSV:
                draw_hue_bar(disp, hsv_low, hsv_high)
                hsv = cv2.cvtColor(color_img, cv2.COLOR_BGR2HSV)
                mask = cv2.inRange(hsv, np.array(hsv_low, np.uint8), np.array(hsv_high, np.uint8))
                cv2.imshow("HSV Mask", mask)
            cv2.imshow(WINDOW, disp)

            key = cv2.waitKey(30) & 0xFF

            if key in (ord("q"), 27):
                break

            elif key == ord("m"):
                mode = MODE_YOLO if mode == MODE_HSV else MODE_HSV
                print(f">> 检测模式切换为: {mode}"
                      + (f" (物体: {YOLO_OBJECT})" if mode == MODE_YOLO else ""))

            elif key == ord("t"):
                torque_on = not torque_on
                try:
                    if torque_on:
                        robot.bus.enable_torque()
                        print(">> 扭矩已锁定")
                    else:
                        robot.bus.disable_torque()
                        print(">> 扭矩已松开，可手动摆姿势")
                except Exception as e:
                    print(f"[警告] 切换扭矩失败: {e}")

            elif key in (ord("c"), ord(" ")):
                if marker is None:
                    print("[跳过] 未检测到标记，调 HSV 后重试")
                    continue
                if cam_xyz is None:
                    print("[跳过] 标记深度无效，换个角度重试")
                    continue
                points.append({"base": base_xyz, "camera": cam_xyz})
                print(f">> 采集第 {len(points)} 组: base={base_xyz} cam={cam_xyz}")

            elif key == ord("d"):
                if points:
                    removed = points.pop()
                    print(f">> 删除最后一组: {removed}")

            elif key == ord("r"):
                points.clear()
                print(">> 已清空所有采集点")

            elif key == ord("s"):
                if len(points) < MIN_POINTS:
                    print(f"[无法求解] 至少需 {MIN_POINTS} 组，当前 {len(points)} 组")
                    continue
                src = np.array([p["camera"] for p in points], dtype=float)
                dst = np.array([p["base"] for p in points], dtype=float)
                T, rmse = umeyama_rigid(src, dst)
                path = save_hand_eye(T, rmse, len(points))
                print("\n" + "=" * 50)
                print(f"标定完成! 使用 {len(points)} 组点")
                print(f"RMSE = {rmse*1000:.2f} mm  "
                      f"({'好' if rmse < 0.01 else '一般' if rmse < 0.03 else '差,建议重采'})")
                print(f"T_base_camera 已保存到: {path}")
                print("T_base_camera =")
                print(np.array_str(T, precision=4, suppress_small=True))
                print("=" * 50 + "\n")

    finally:
        cv2.destroyAllWindows()
        try:
            cam.stop()
        except Exception:
            pass
        # 退出时重新锁定扭矩，避免机械臂失力垂落
        try:
            robot.bus.enable_torque()
        except Exception:
            pass
        print("已退出标定（相机已关闭，扭矩已恢复锁定）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
