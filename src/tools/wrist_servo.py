"""
腕相机像素伺服的几何工具（Eye-in-Hand 精抓）。

核心思想:
  - 相机刚性固连在夹爪/腕部上 → 杯心像素对「夹爪自身坐标系」的位移响应
    与 shoulder_pan 无关（雅可比 pan-不变）。因此所有移动都表达在
    「夹爪水平系」：前向轴 + 左向轴（都拍平到 base XY 平面）。
  - 标定一次像素雅可比 J：Δpixel = J · [df, dl]（df 前向米, dl 左向米）。
  - 伺服时 [df,dl] = J⁻¹ · (目标像素 − 当前像素)，闭环迭代对心。

坐标约定:
  forward_xy = normalize(proj_xy(R_ee @ [1,0,0]))   夹爪前向的水平投影
  left_xy    = z_base × forward_xy                   右手系→左向
"""

import logging
import time
from typing import Sequence

import numpy as np

from . import (
    EE_FORWARD_AXIS_LOCAL,
    FK_JOINT_NAMES,
    IK_ERROR_TOL_MM,
    SERVO_DEADBAND_PX,
    SERVO_GAIN,
    SERVO_MAX_ITERS,
    SERVO_MAX_MISSES,
    SERVO_MAX_STEP,
    WRIST_SERVO_PATH,
)
from .kinematics import forward_kinematics_matrix, inverse_kinematics
from .robot import STEP_DELAY, get_robot

logger = logging.getLogger(__name__)


def read_joints_raw() -> list[float]:
    """读取当前 6 个关节硬件原始角度（度）。"""
    robot = get_robot()
    obs = robot.get_observation()
    return [round(float(obs.get(f"{j}.pos", 0.0)), 2) for j in FK_JOINT_NAMES]


def gripper_horizontal_axes(joints: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """返回夹爪水平系的 (前向轴, 左向轴)，均为 base 系单位向量且 z=0。

    前向轴 = 末端「前向局部轴」(EE_FORWARD_AXIS_LOCAL, SO101 实测为局部 Z)
    在 XY 平面的投影；左向轴 = z × 前向。
    随 shoulder_pan 自动旋转 → 任意抓取角度下几何一致。
    """
    T = forward_kinematics_matrix(joints)
    R = T[:3, :3]
    f = R @ np.array(EE_FORWARD_AXIS_LOCAL, dtype=float)
    f_xy = np.array([f[0], f[1], 0.0])
    n = np.linalg.norm(f_xy)
    if n < 1e-6:
        # 前向轴几乎竖直（如夹爪垂直朝下），退化用局部 X 轴投影
        x = R @ np.array([1.0, 0.0, 0.0])
        f_xy = np.array([x[0], x[1], 0.0])
        n = np.linalg.norm(f_xy)
    f_xy = f_xy / n
    left_xy = np.cross(np.array([0.0, 0.0, 1.0]), f_xy)
    return f_xy, left_xy


def _cartesian_line(start_joints, target_pos, waypoint_step: float = 0.005) -> tuple[list[float], float, str | None]:
    """从 start_joints 走笛卡尔直线到 base 系 target_pos（锁姿态、密集路径点）。

    返回 (到达关节角, 末端IK误差mm, 错误信息或None)。只发 send_action 快速跟随，
    不做过冲补偿（由调用方在整段末尾统一收敛）。
    """
    robot = get_robot()
    T0 = forward_kinematics_matrix(start_joints)
    pos0 = T0[:3, 3].astype(float)
    target = np.array(target_pos, dtype=float)

    dist = float(np.linalg.norm(target - pos0))
    n = max(1, int(np.ceil(dist / waypoint_step))) if dist > 1e-9 else 1

    cur = list(start_joints)
    last_err = 0.0
    for i in range(1, n + 1):
        wp = pos0 + (target - pos0) * (i / n)
        q, err_mm = inverse_kinematics(
            (float(wp[0]), float(wp[1]), float(wp[2])),
            cur, keep_orientation=True,
        )
        if err_mm > IK_ERROR_TOL_MM:
            # 工作空间边缘：姿态软约束与位置互相妥协推高误差（实测21mm+被拒）。
            # 退化为纯位置 IK 重试——位置优先，单路径点的姿态漂移很小。
            q, err_mm = inverse_kinematics(
                (float(wp[0]), float(wp[1]), float(wp[2])),
                cur, keep_orientation=False,
            )
            if err_mm > IK_ERROR_TOL_MM:
                return cur, err_mm, f"路径点 {i}/{n} 不可达：IK 误差 {err_mm}mm > {IK_ERROR_TOL_MM}mm"
        robot.send_action({f"{FK_JOINT_NAMES[j]}.pos": q[j] for j in range(5)})
        cur = q
        last_err = err_mm
        if i < n:
            time.sleep(STEP_DELAY)
    return cur, last_err, None


def move_gripper_horizontal(df: float, dl: float, lift: float = 0.0,
                            waypoint_step: float = 0.005,
                            z_lock: float | None = None) -> dict:
    """在夹爪水平系内平移末端：前向 df 米 + 左向 dl 米，走【笛卡尔直线】。

    为什么走直线：smooth_move 是关节空间插值，纯水平位移对应末端一条弧
    (shoulder_lift/elbow 联动)，中途高度先沉后回 → "下上下上"。改为笛卡尔
    直线：按 waypoint_step 密集切路径点、每点单独 IK、全锁高度 → 走水平直线。

    lift>0 时走【门型轨迹】：先垂直抬升 lift → 高处水平移动 → 垂直下降回 z0。
    重力下垂导致的残余画弧发生在抬高处，不会碰到目标物；终点仍是 z0、pos0+Δ，
    「退Δ/进Δ回到抓取几何」不受影响。

    Args:
        df, dl: 前向/左向位移(米)
        lift:   门型抬升高度(米)，0=纯水平直线
        waypoint_step: 笛卡尔路径点间距(米)
        z_lock: 终点绝对高度(米)。伺服多轮调用时传固定值，防止每轮以「当前实测z」
                为基准导致高度逐轮下沉（棘轮效应）。None=用当前起始高度 z0。

    返回 dict（含 success / ik_error_mm）；任一路径点不可达即中断返回失败。
    """
    joints0 = read_joints_raw()
    T0 = forward_kinematics_matrix(joints0)
    pos0 = T0[:3, 3].astype(float)
    z_end = float(pos0[2]) if z_lock is None else float(z_lock)
    f_xy, left_xy = gripper_horizontal_axes(joints0)
    horiz = df * f_xy + dl * left_xy
    horiz[2] = 0.0

    # 门型顶点从「起始高度 + lift」抬升；终点强制回到 z_end（可锁定绝对高度）
    p_up = pos0 + np.array([0.0, 0.0, lift])
    p_far = np.array([pos0[0] + horiz[0], pos0[1] + horiz[1], float(pos0[2]) + lift])
    p_end = np.array([pos0[0] + horiz[0], pos0[1] + horiz[1], z_end])

    cur = list(joints0)
    for target in (p_up, p_far, p_end):
        cur, err_mm, errmsg = _cartesian_line(cur, target, waypoint_step)
        if errmsg is not None:
            return {"success": False, "error": errmsg, "ik_error_mm": err_mm}

    # 终点过冲补偿收敛，保证最终高度/位置精确
    from .robot import smooth_move
    smooth_move({f"{FK_JOINT_NAMES[j]}.pos": cur[j] for j in range(5)})

    return {"success": True, "ik_error_mm": err_mm,
            "lift": lift, "dist_m": round(float(np.linalg.norm(horiz)), 4)}


def _load_servo_yaml() -> dict:
    """读取 wrist_servo.yaml 全量字典；文件不存在/损坏返回 {}。"""
    import yaml
    from pathlib import Path

    p = Path(WRIST_SERVO_PATH)
    if not p.exists():
        return {}
    try:
        with open(p) as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _update_servo_yaml(fields: dict) -> None:
    """合并写 wrist_servo.yaml：只更新给定字段，保留其余（雅可比/目标像素互不覆盖）。"""
    import yaml
    from pathlib import Path
    from . import CONFIG_DIR

    d = _load_servo_yaml()
    d.update(fields)
    Path(CONFIG_DIR).mkdir(parents=True, exist_ok=True)
    with open(WRIST_SERVO_PATH, "w") as f:
        yaml.safe_dump(d, f)


def save_jacobian(J: np.ndarray, step: float, image_size: tuple[int, int]) -> None:
    """保存像素雅可比到 yaml。J: 2×2，列=[前向, 左向]，行=[du, dv]（像素/米）。"""
    _update_servo_yaml({
        "PIXEL_JACOBIAN": [[round(float(v), 3) for v in row] for row in J],
        "CALIB_STEP_M": round(float(step), 4),
        "IMAGE_SIZE": list(image_size),
    })


def load_jacobian() -> np.ndarray | None:
    """读取像素雅可比 2×2；未标定返回 None。"""
    d = _load_servo_yaml()
    if "PIXEL_JACOBIAN" not in d:
        return None
    return np.array(d["PIXEL_JACOBIAN"], dtype=float)


def save_align_target(uv: tuple[float, float], grasp_z: float) -> None:
    """保存完美示范的目标杯心像素 (u0,v0) 和抓取高度到 yaml（不动雅可比字段）。

    grasp_z: 示范抓取位的末端 base 系 Z（门型后退保持 z0 → 观察位 z = 抓取 z）。
    """
    _update_servo_yaml({
        "TARGET_PIXEL": [round(float(uv[0]), 2), round(float(uv[1]), 2)],
        "GRASP_Z": round(float(grasp_z), 4),
    })


def load_align_target() -> tuple[float, float] | None:
    """读取目标杯心像素 (u0,v0)；未标定返回 None。"""
    d = _load_servo_yaml()
    t = d.get("TARGET_PIXEL")
    if t is None:
        return None
    return float(t[0]), float(t[1])


def load_grasp_z() -> float | None:
    """读取示范抓取高度（base 系 Z，米）；未标定返回 None。"""
    d = _load_servo_yaml()
    z = d.get("GRASP_Z")
    return float(z) if z is not None else None


def servo_align(settle: float = 0.4) -> dict:
    """腕相机像素伺服对心（Eye-in-Hand 闭环）。

    前提：末端已处于「观察位」（与标定 J、存 (u0,v0) 时同一后退几何）。
    循环：测杯心像素 → 误差 = 目标 − 当前 → [df,dl] = J⁻¹·误差·增益 →
    move_gripper_horizontal 走一步 → 重拍，直到误差 < 死区。

    收敛后杯心像素 = 完美示范像素 → 前进 OBSERVE_RETREAT 即还原抓取几何。

    Returns:
        dict: success / iters / final_error_px / history（每轮误差与位移）
    """
    from .wrist_cam import detect_cup_pixel_median

    J = load_jacobian()
    if J is None:
        return {"success": False, "error": "未标定像素雅可比，先运行 calibrate_wrist_jacobian.py"}
    target = load_align_target()
    if target is None:
        return {"success": False, "error": "未标定目标像素，先运行 calibrate_align_target.py"}
    try:
        J_inv = np.linalg.inv(J)
    except np.linalg.LinAlgError:
        return {"success": False, "error": "雅可比奇异，无法求逆，请重新标定"}

    # 锁定伺服全程的绝对高度：以进入观察位时的当前 z 为基准，防止逐轮下沉。
    z_ref = float(forward_kinematics_matrix(read_joints_raw())[2, 3])

    # 左向补偿：把目标像素平移「夹爪左移 SERVO_LEFT_OFFSET 米对应的像素量」，
    # 使收敛姿态整体左移（修固定爪蹭杯左壁）。J @ [0, δ] = 左列 · δ。
    from . import SERVO_LEFT_OFFSET
    if abs(SERVO_LEFT_OFFSET) > 1e-9:
        shift = J @ np.array([0.0, SERVO_LEFT_OFFSET])
        target = (target[0] + float(shift[0]), target[1] + float(shift[1]))
    logger.info("servo_align 开始: 目标像素=(%.1f,%.1f) 左偏=%.3fm z_ref=%.4f",
                target[0], target[1], SERVO_LEFT_OFFSET, z_ref)

    history = []
    misses = 0
    for it in range(1, SERVO_MAX_ITERS + 1):
        time.sleep(settle)
        cur = detect_cup_pixel_median(n=5, min_valid=3)
        if cur is None:
            misses += 1
            logger.warning("servo_align: 第 %d 轮漏检 (%d/%d)", it, misses, SERVO_MAX_MISSES)
            if misses >= SERVO_MAX_MISSES:
                return {"success": False, "error": f"连续 {misses} 轮未检测到杯子，保持不动退出",
                        "iters": it, "history": history}
            continue
        misses = 0

        err = np.array([target[0] - cur[0], target[1] - cur[1]])  # [du, dv]
        err_norm = float(np.linalg.norm(err))
        if err_norm < SERVO_DEADBAND_PX:
            logger.info("servo_align: 第 %d 轮 像素=(%.1f,%.1f) 误差=%.1fpx < 死区 → 收敛",
                        it, cur[0], cur[1], err_norm)
            history.append({"iter": it, "pixel": [round(cur[0], 1), round(cur[1], 1)],
                            "error_px": round(err_norm, 1), "move": None})
            return {"success": True, "iters": it, "final_error_px": round(err_norm, 1),
                    "history": history}

        # 像素误差 → 夹爪水平系位移，比例增益 + 限幅防过冲
        dfl = J_inv @ err * SERVO_GAIN
        scale = SERVO_MAX_STEP / max(float(np.max(np.abs(dfl))), 1e-9)
        if scale < 1.0:
            dfl = dfl * scale
        df, dl = float(dfl[0]), float(dfl[1])

        logger.info("servo_align: 第 %d 轮 像素=(%.1f,%.1f) 误差[du,dv]=[%.1f,%.1f](%.1fpx) "
                    "→ 移动[前=%.4f,左=%.4f]m", it, cur[0], cur[1], err[0], err[1], err_norm, df, dl)
        history.append({"iter": it, "pixel": [round(cur[0], 1), round(cur[1], 1)],
                        "error_px": round(err_norm, 1),
                        "move": {"df_m": round(df, 4), "dl_m": round(dl, 4)}})
        r = move_gripper_horizontal(df, dl, z_lock=z_ref)
        if not r.get("success"):
            return {"success": False, "error": f"伺服移动失败: {r.get('error')}",
                    "iters": it, "history": history}

    logger.info("servo_align: %d 轮未收敛，最后误差 %.1fpx", SERVO_MAX_ITERS, err_norm)
    return {"success": False, "error": f"{SERVO_MAX_ITERS} 轮未收敛，最后误差 {err_norm:.1f}px",
            "iters": SERVO_MAX_ITERS, "final_error_px": round(err_norm, 1), "history": history}
