#!/usr/bin/env python
"""
腕相机对心目标像素标定（视觉伺服第三步：完美示范存 u₀,v₀）。

目的:
  做一次「完美抓取示范」：手动把夹爪摆到杯心正好在两指中间的抓取位，
  然后门型后退到观察位，记录此时腕相机看到的杯心像素 (u0,v0)。
  伺服时只要把杯心像素调回 (u0,v0)，再前进同样距离，就还原了完美抓取几何。

前置:
  已完成 calibrate_wrist_jacobian.py（config/wrist_servo.yaml 有 PIXEL_JACOBIAN）。
  目标像素与雅可比共存于同一 yaml，互不覆盖。

用法:
    conda activate lerobotEnv
    cd ~/python_pjk/robotArm/src
    python calibrate_align_target.py

流程:
    1. 按 t 松开扭矩，手动把夹爪摆到【完美抓取位】——杯心在两指正中间
       （夹爪不必闭合，位置对准即可；杯子此后不能再动）
    2. 按 t 锁定扭矩
    3. 按 b 门型后退到观察位（与伺服/雅可比标定完全同一几何）
       确认画面里能稳定检测到杯子
    4. 按 空格 连拍取中位数，保存 (u0,v0) 到 config/wrist_servo.yaml
    5. （可选）按 f 前进返回抓取位，肉眼验证杯心是否仍在两指中间
    q/ESC 退出

安全:
    后退/前进各 8cm 门型轨迹，确保路径上无障碍。
"""

import logging
import time

import cv2

import tools  # noqa: F401
from tools import OBSERVE_LIFT, OBSERVE_RETREAT
from tools.robot import get_robot
from tools.wrist_cam import detect_cup_center, detect_cup_pixel_median, get_wrist_camera
from tools.wrist_servo import (
    load_align_target,
    move_gripper_horizontal,
    read_joints_raw,
    save_align_target,
)
from tools.kinematics import forward_kinematics_matrix

logging.basicConfig(level=logging.WARNING)
WINDOW = "Align Target Calib"
SETTLE = 0.4  # 移动后沉降等待(秒)


def main():
    robot = get_robot()
    cam = get_wrist_camera()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    torque_on = True
    saved = load_align_target()  # 已有目标则叠加显示
    at_observe = False           # 是否已后退到观察位

    print("[i] t松扭矩摆【完美抓取位】 → t锁定 → b后退观察位 → 空格保存(u0,v0)"
          " → f前进验证 → q退出")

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
        if saved is not None:
            # 已保存的目标像素画十字，方便对照当前杯心
            cv2.drawMarker(disp, (int(saved[0]), int(saved[1])), (255, 0, 255),
                           cv2.MARKER_CROSS, 20, 2)
            cv2.putText(disp, f"target ({saved[0]:.0f},{saved[1]:.0f})", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        cv2.putText(disp, f"Torque:{'ON' if torque_on else 'OFF(movable)'}  "
                          f"Pos:{'OBSERVE' if at_observe else 'GRASP'}  "
                          f"[t]torque [b]retreat [space]save [f]forward [q]quit",
                    (10, disp.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.imshow(WINDOW, disp)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("t"):
            torque_on = not torque_on
            try:
                robot.bus.enable_torque() if torque_on else robot.bus.disable_torque()
                print(">> 扭矩", "锁定" if torque_on else "松开（可手动摆完美抓取位）")
                if not torque_on:
                    at_observe = False  # 手动摆过就重新视为抓取位
            except Exception as e:
                print("扭矩切换失败:", e)
        elif key == ord("b"):
            if not torque_on:
                print("[!] 请先按 t 锁定扭矩再后退")
                continue
            print(f"[i] 门型后退 {OBSERVE_RETREAT*100:.0f}cm（抬升{OBSERVE_LIFT*100:.0f}cm）到观察位 ...")
            r = move_gripper_horizontal(-OBSERVE_RETREAT, 0.0, lift=OBSERVE_LIFT)
            ok = r.get("success")
            print("    结果:", "OK" if ok else f"失败: {r.get('error')}",
                  f"(ik_error={r.get('ik_error_mm')}mm)")
            if ok:
                at_observe = True
        elif key == ord("f"):
            if not torque_on:
                print("[!] 请先按 t 锁定扭矩再前进")
                continue
            print(f"[i] 门型前进 {OBSERVE_RETREAT*100:.0f}cm 返回抓取位，肉眼验证对心 ...")
            r = move_gripper_horizontal(OBSERVE_RETREAT, 0.0, lift=OBSERVE_LIFT)
            ok = r.get("success")
            print("    结果:", "OK" if ok else f"失败: {r.get('error')}",
                  f"(ik_error={r.get('ik_error_mm')}mm)")
            if ok:
                at_observe = False
        elif key == ord(" "):
            if not at_observe:
                print("[!] 当前不在观察位：请先 b 后退，(u0,v0) 必须在观察位采集")
                continue
            print("[i] 连拍取杯心像素中位数 ...")
            time.sleep(SETTLE)
            uv = detect_cup_pixel_median(n=8, min_valid=5)
            if uv is None:
                print("[!] 检测失败（有效帧不足），请确认杯子在视野内后重试")
                continue
            # 观察位 z = 抓取位 z（门型后退保持 z0）→ 直接取当前 FK 高度作为抓取高度
            grasp_z = float(forward_kinematics_matrix(read_joints_raw())[2, 3])
            save_align_target(uv, grasp_z)
            saved = uv
            print(f"[✓] 目标像素 (u0,v0) = ({uv[0]:.1f}, {uv[1]:.1f})，"
                  f"抓取高度 GRASP_Z = {grasp_z:.4f}m 已保存到 config/wrist_servo.yaml")
            print("    可按 f 前进验证：杯心应回到两指正中间")

    try:
        robot.bus.enable_torque()
    except Exception:
        pass
    cam.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
