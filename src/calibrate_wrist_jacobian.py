#!/usr/bin/env python
"""
腕相机像素雅可比标定（视觉伺服第二步）。

目的:
  测出「夹爪水平系(前/左)移动」→「杯心像素变化」的映射 J（2×2）。
  伺服时用 J⁻¹ 把像素误差换算成移动方向，实现闭环对心。
  相机固连夹爪 → J 与 shoulder_pan 无关，只需标定一次。

原理:
  在观察位对每个轴做中心差分：前向 ±step、左向 ±step，各测杯心像素，
  J 列 = Δpixel / (2·step)，单位「像素/米」。

用法:
    conda activate lerobotEnv
    cd ~/python_pjk/robotArm/src
    python calibrate_wrist_jacobian.py

流程:
    1. 按 t 松开扭矩，手动把机械臂摆到「粗定位位」——正对杯子上方、杯子在视野内
    2. 按 t 锁定扭矩
    3. 按 b 自动沿夹爪前向退 8cm 到「观察位」——严格复现将来伺服时的视角
       （这一步让标定视角 = 伺服视角，J 才最准；退后确认杯子仍清晰居中）
    4. 按 空格 开始自动标定（机械臂会小幅前后左右各动一下，请留出空间）
    5. 标定完成自动存 config/wrist_servo.yaml，打印 J 和条件数
    q/ESC 退出

安全:
    step 默认 2cm，动作小；确保周围无障碍。杯子须全程在视野内。
"""

import logging
import sys
import time

import cv2
import numpy as np

import tools  # noqa: F401
from tools import JACOBIAN_CALIB_STEP, OBSERVE_LIFT, OBSERVE_RETREAT
from tools.robot import get_robot
from tools.wrist_cam import get_wrist_camera, detect_cup_center, detect_cup_pixel_median
from tools.wrist_servo import move_gripper_horizontal, read_joints_raw, save_jacobian

logging.basicConfig(level=logging.WARNING)
WINDOW = "Wrist Jacobian Calib"
SETTLE = 0.4  # 每次移动后沉降等待(秒)


def measure_pixel() -> tuple[float, float] | None:
    """沉降后测杯心像素中位数。"""
    time.sleep(SETTLE)
    return detect_cup_pixel_median(n=6, min_valid=3)


def calibrate_axis(df: float, dl: float, step: float) -> np.ndarray | None:
    """对某轴做 +step/-step 中心差分，返回 Δpixel/(2·step)（像素/米）。

    df,dl 为单位方向（前向轴给 (1,0)，左向轴给 (0,1)）。
    """
    # +step
    r = move_gripper_horizontal(df * step, dl * step)
    if not r.get("success"):
        print(f"[!] +step 移动失败: {r.get('error')}")
        return None
    p_plus = measure_pixel()
    # -2*step 到另一侧
    r = move_gripper_horizontal(-2 * df * step, -2 * dl * step)
    if not r.get("success"):
        print(f"[!] -step 移动失败: {r.get('error')}")
        return None
    p_minus = measure_pixel()
    # 回中
    move_gripper_horizontal(df * step, dl * step)

    if p_plus is None or p_minus is None:
        print("[!] 试探过程中杯子丢失，标定失败")
        return None
    d = (np.array(p_plus) - np.array(p_minus)) / (2.0 * step)
    return d  # [du/m, dv/m]


def run_calibration(cam) -> bool:
    step = JACOBIAN_CALIB_STEP
    print(f"\n[i] 开始标定，step={step*100:.1f}cm ...")

    p0 = measure_pixel()
    if p0 is None:
        print("[!] 起始位未检测到杯子，取消。请让杯子居中后重试。")
        return False
    print(f"[i] 起始杯心像素: ({p0[0]:.1f}, {p0[1]:.1f})")

    print("[i] 标定 前向轴 ...")
    col_f = calibrate_axis(1.0, 0.0, step)
    if col_f is None:
        return False
    print(f"    前向 1m → Δpixel = ({col_f[0]:.1f}, {col_f[1]:.1f})")

    print("[i] 标定 左向轴 ...")
    col_l = calibrate_axis(0.0, 1.0, step)
    if col_l is None:
        return False
    print(f"    左向 1m → Δpixel = ({col_l[0]:.1f}, {col_l[1]:.1f})")

    # J 列 = [前向, 左向]，行 = [du, dv]
    J = np.column_stack([col_f, col_l])
    cond = np.linalg.cond(J)
    print(f"\n[✓] 像素雅可比 J (像素/米):\n{J}")
    print(f"[i] 条件数 = {cond:.1f}", "（<10 良好；过大说明两轴响应太接近，几何欠佳）")

    save_jacobian(J, step, (cam.width, cam.height))
    print(f"[✓] 已保存到 config/wrist_servo.yaml")
    return True


def main():
    robot = get_robot()
    cam = get_wrist_camera()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    torque_on = True
    print("[i] t松扭矩摆观察位 → t锁定 → 空格开始标定 → q退出")

    while True:
        frame = cam.capture(flush=1)
        det = detect_cup_center(frame)
        disp = frame.copy()
        if det is not None:
            u, v = det["center"]
            x1, y1, x2, y2 = det["bbox"]
            cv2.rectangle(disp, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.circle(disp, (int(u), int(v)), 5, (0, 0, 255), -1)
            cv2.putText(disp, f"cup ({u:.0f},{v:.0f})", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(disp, "no cup", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(disp, f"Torque:{'ON' if torque_on else 'OFF(movable)'}  "
                          f"[t]torque [b]retreat{OBSERVE_RETREAT*100:.0f}cm [space]calibrate [q]quit",
                    (10, disp.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.imshow(WINDOW, disp)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("t"):
            torque_on = not torque_on
            try:
                robot.bus.enable_torque() if torque_on else robot.bus.disable_torque()
                print(">> 扭矩", "锁定" if torque_on else "松开（可手动摆姿势）")
            except Exception as e:
                print("扭矩切换失败:", e)
        elif key == ord("b"):
            if not torque_on:
                print("[!] 请先按 t 锁定扭矩再后退")
                continue
            print(f"[i] 沿夹爪前向门型后退 {OBSERVE_RETREAT*100:.0f}cm"
                  f"（抬升{OBSERVE_LIFT*100:.0f}cm）到观察位 ...")
            r = move_gripper_horizontal(-OBSERVE_RETREAT, 0.0, lift=OBSERVE_LIFT)
            print("    结果:", "OK" if r.get("success") else f"失败: {r.get('error')}",
                  f"(ik_error={r.get('ik_error_mm')}mm)")
        elif key == ord(" "):
            if not torque_on:
                print("[!] 请先按 t 锁定扭矩再标定")
                continue
            ok = run_calibration(cam)
            print("[结果]", "成功 ✅" if ok else "失败 ❌，可重试")

    try:
        robot.bus.enable_torque()
    except Exception:
        pass
    cam.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
