"""
粗定位运动 MCP 工具（Phase 5 + 7）：base 坐标 → IK 逆解 → 平滑移动。

设计要点:
  - 全程使用硬件原始关节角（与 get_ee_position / smooth_move 一致），
    不涉及 move_arm 的用户视角方向翻转，避免坐标混乱。
  - IK 前后做双重安全检查：关节限位 + 位置误差容差，不可达则拒绝执行。
  - 抓取采用「先到上方接近位，再下降」的 coarse-to-fine 策略，不直接扎向目标。
"""

from typing import Any

from . import (
    APPROACH_HEIGHT,
    FK_JOINT_NAMES,
    GRASP_DESCEND,
    GRASP_STRENGTH,
    GRIPPER,
    IK_ERROR_TOL_MM,
    JOINT_LIMITS,
    LIFT_HEIGHT,
    RELEASE_OPENNESS,
    mcp,
)
from .kinematics import forward_kinematics, inverse_kinematics
from .robot import get_robot, smooth_move


def _read_joints_raw() -> list[float]:
    """读取当前 6 个关节的硬件原始角度（度）。"""
    robot = get_robot()
    obs = robot.get_observation()
    return [round(float(obs.get(f"{j}.pos", 0.0)), 2) for j in FK_JOINT_NAMES]


def _check_limits(joints: list[float]) -> list[str]:
    """检查 5 个臂关节是否超限，返回越界描述列表（空=全部合法）。"""
    violations = []
    for i, name in enumerate(FK_JOINT_NAMES[:5]):
        lo, hi = JOINT_LIMITS[name]
        if not (lo <= joints[i] <= hi):
            violations.append(f"{name}={joints[i]:.1f}° 超出[{lo},{hi}]")
    return violations


def _move_to_xyz(target_xyz, keep_orientation: bool = False) -> dict[str, Any]:
    """内部：IK 求解并移动到 base 系 target_xyz。返回结果 dict。"""
    current = _read_joints_raw()
    joints, err_mm = inverse_kinematics(
        target_xyz, current, keep_orientation=keep_orientation
    )

    # 安全检查 1：IK 位置误差
    if err_mm > IK_ERROR_TOL_MM:
        return {
            "success": False,
            "error": f"目标不可达：IK 位置误差 {err_mm}mm > {IK_ERROR_TOL_MM}mm",
            "target_xyz": list(target_xyz),
            "ik_error_mm": err_mm,
        }

    # 安全检查 2：关节限位
    violations = _check_limits(joints)
    if violations:
        return {
            "success": False,
            "error": "目标超出关节限位：" + "; ".join(violations),
            "target_xyz": list(target_xyz),
            "ik_joints": dict(zip(FK_JOINT_NAMES, joints)),
        }

    # 执行：发送原始关节角（保留当前夹爪角度）
    targets = {f"{FK_JOINT_NAMES[i]}.pos": joints[i] for i in range(5)}
    result = smooth_move(targets)

    return {
        "success": True,
        "target_xyz": [round(float(v), 4) for v in target_xyz],
        "ik_error_mm": err_mm,
        "joints_sent": {FK_JOINT_NAMES[i]: joints[i] for i in range(5)},
        "reached": result,
    }


@mcp.tool(
    name="move_to_xyz",
    description=(
        "移动机械臂末端到指定的 base 坐标系三维位置（米）。"
        "内部用 IK 逆解关节角，保持当前末端朝向，平滑移动。"
        "会做关节限位和可达性检查，不可达则拒绝执行并说明原因。"
        "keep_orientation=true 时软约束保持当前朝向（更稳），默认只保证位置。"
    ),
)
def move_to_xyz(x: float, y: float, z: float, keep_orientation: bool = False) -> dict[str, Any]:
    return _move_to_xyz((x, y, z), keep_orientation=keep_orientation)


@mcp.tool(
    name="move_to_approach",
    description=(
        "粗定位（Phase 5）：移动到目标物体正上方的接近位，不直接抓取。"
        "传入目标 base 坐标 (x,y,z)（如 cup_position_base 的结果），"
        "机械臂末端移到其上方 approach_height 米处（默认 0.10m）。"
        "为后续精定位/视觉伺服留出安全余量。"
    ),
)
def move_to_approach(x: float, y: float, z: float, approach_height: float = APPROACH_HEIGHT) -> dict[str, Any]:
    approach_xyz = (x, y, z + approach_height)
    res = _move_to_xyz(approach_xyz, keep_orientation=False)
    res["phase"] = "approach"
    res["target_object_xyz"] = [round(x, 4), round(y, 4), round(z, 4)]
    res["approach_height"] = approach_height
    return res


def _set_gripper(pos: float) -> float:
    """底层设置夹爪舵机位置（0=闭合, 100=张开），返回实际到达值。"""
    result = smooth_move({f"{GRIPPER}.pos": max(0.0, min(100.0, pos))})
    return result.get(GRIPPER, pos)


@mcp.tool(
    name="grasp_sequence",
    description=(
        "抓取序列（Phase 8）：在当前对齐位置执行「下降→夹紧→抬升」。"
        "descend 或 descend_to_z 二选一：前者相对下降(米,默认0.06)，后者指定绝对Z(米)。"
        "lift 抬升高度(米,默认0.10)，strength 夹力0-100。"
    ),
)
def grasp_sequence(
    descend: float = GRASP_DESCEND,
    lift: float = LIFT_HEIGHT,
    strength: float = GRASP_STRENGTH,
    descend_to_z: float | None = None,
) -> dict[str, Any]:
    steps = []

    # 1) 张开夹爪
    op = _set_gripper(RELEASE_OPENNESS)
    steps.append({"step": "open", "gripper_pos": round(op, 2)})

    # 2) 下降到抓取高度
    cur = list(forward_kinematics(_read_joints_raw()))
    if descend_to_z is not None:
        down_target = (cur[0], cur[1], descend_to_z)
    else:
        down_target = (cur[0], cur[1], cur[2] - descend)
    mv_down = _move_to_xyz(down_target, keep_orientation=False)
    steps.append({"step": "descend", "target_z": round(down_target[2], 4),
                  "success": mv_down.get("success"), "ik_error_mm": mv_down.get("ik_error_mm")})
    if not mv_down.get("success"):
        return {"success": False, "error": "下降失败: " + mv_down.get("error", ""), "steps": steps}

    # 3) 夹紧
    gp = _set_gripper(100.0 - strength)
    steps.append({"step": "grip", "gripper_pos": round(gp, 2), "gripping": gp < 50})

    # 4) 抬升
    cur2 = list(forward_kinematics(_read_joints_raw()))
    up_target = (cur2[0], cur2[1], cur2[2] + lift)
    mv_up = _move_to_xyz(up_target, keep_orientation=False)
    steps.append({"step": "lift", "target_z": round(up_target[2], 4),
                  "success": mv_up.get("success"), "ik_error_mm": mv_up.get("ik_error_mm")})
    if not mv_up.get("success"):
        return {"success": False, "error": "抬升失败: " + mv_up.get("error", ""), "steps": steps}

    return {"success": True, "steps": steps, "message": "抓取序列完成"}


def _enter_observe() -> dict[str, Any]:
    """门型后退 OBSERVE_RETREAT + 下降到示范抓取高度 GRASP_Z，进入伺服观察位。

    这是伺服对心的几何前提：观察位 z 必须 = 示范观察位 z，J/(u0,v0) 才成立。
    返回 {success, retreat, descend, grasp_z}；任一步失败即中断。
    """
    from . import OBSERVE_LIFT, OBSERVE_RETREAT
    from .kinematics import forward_kinematics_matrix
    from .wrist_servo import load_grasp_z, move_gripper_horizontal

    grasp_z = load_grasp_z()
    if grasp_z is None:
        return {"success": False, "error": "未标定 GRASP_Z，先运行 calibrate_align_target.py"}

    # 门型后退：让腕相机看清杯子，且后续下降不会碰杯
    r = move_gripper_horizontal(-OBSERVE_RETREAT, 0.0, lift=OBSERVE_LIFT)
    if not r.get("success"):
        return {"success": False, "stage": "retreat", "error": r.get("error"),
                "retreat": {"ik_error_mm": r.get("ik_error_mm")}}

    # 下降到示范抓取高度（在杯后方 OBSERVE_RETREAT 处，下降安全）
    T = forward_kinematics_matrix(_read_joints_raw())
    mv = _move_to_xyz((float(T[0, 3]), float(T[1, 3]), grasp_z), keep_orientation=False)
    if not mv.get("success"):
        return {"success": False, "stage": "descend", "error": mv.get("error"),
                "descend": {"ik_error_mm": mv.get("ik_error_mm")}}

    return {"success": True, "grasp_z": grasp_z,
            "retreat": {"ik_error_mm": r.get("ik_error_mm")},
            "descend": {"ik_error_mm": mv.get("ik_error_mm")}}


def _exit_observe() -> dict[str, Any]:
    """门型前进 OBSERVE_ADVANCE，还原示范抓取几何（杯心落两指正中）。

    伺服对心完成后调用。只做前进，不夹取不抬升——夹紧/抬升由调用方
    （pick_cup 或手动）在前进后执行，便于单独验证前进几何。
    """
    from . import OBSERVE_ADVANCE, OBSERVE_LIFT
    from .wrist_servo import move_gripper_horizontal

    r = move_gripper_horizontal(OBSERVE_ADVANCE, 0.0, lift=OBSERVE_LIFT)
    if not r.get("success"):
        return {"success": False, "stage": "advance", "error": r.get("error"),
                "advance": {"ik_error_mm": r.get("ik_error_mm")}}
    return {"success": True, "advance": {"ik_error_mm": r.get("ik_error_mm")}}


@mcp.tool(
    name="wrist_enter_observe",
    description=(
        "进入腕相机伺服观察位：门型后退 OBSERVE_RETREAT + 下降到示范抓取高度 GRASP_Z。"
        "调用前应已粗定位到杯心上方。之后即可调 wrist_servo_align 做像素对心。"
        "需先完成 calibrate_align_target（提供 GRASP_Z）。"
    ),
)
def wrist_enter_observe() -> dict[str, Any]:
    return _enter_observe()


@mcp.tool(
    name="wrist_exit_observe",
    description=(
        "退出观察位：门型前进 OBSERVE_RETREAT 还原示范抓取几何（杯心落两指正中）。"
        "伺服对心完成后调用；返回后夹爪正对杯子，可执行夹紧/抬升。"
        "本工具只前进不夹取，便于单独验证前进几何是否正确。"
    ),
)
def wrist_exit_observe() -> dict[str, Any]:
    return _exit_observe()


@mcp.tool(
    name="pick_cup",
    description=(
        "端到端自动抓取（Eye-in-Hand 视觉伺服闭环）：深度相机检测→粗定位到杯心上方→"
        "门型后退到观察位→下降到示范抓取高度→腕相机像素伺服对心→门型前进还原抓取几何→"
        "夹紧→抬升。需先完成手眼标定、calibrate_wrist_jacobian、calibrate_align_target。"
        "object_name 目标物体（默认 cup）。这是最高层的一键抓取工具。"
    ),
)
def pick_cup(object_name: str = "cup") -> dict[str, Any]:
    from . import CUP_Z_OVERRIDE
    from .handeye import cup_position_base
    from .wrist_servo import load_grasp_z, servo_align

    log = {}

    # 0) 前置检查：伺服标定齐全才动机械臂
    if load_grasp_z() is None:
        return {"success": False, "stage": "precheck",
                "error": "未标定对心目标（GRASP_Z/TARGET_PIXEL），先运行 calibrate_align_target.py"}

    # 1) 深度相机检测 + 坐标转换（Phase 4）
    cup = cup_position_base()
    if not cup.get("success") or cup.get("count", 0) == 0:
        return {"success": False, "stage": "detect", "error": "未检测到目标或未标定", "detail": cup}
    b = cup["cups"][0]["base_xyz"]
    log["detected_base_xyz"] = b

    # 1.5) Z 修正：深度射线常穿入杯口内壁/背景，导致 base Z 偏低甚至为负。
    #      桌面平坦时抓取高度恒定 → XY 信视觉，Z 用固定值 CUP_Z_OVERRIDE。
    cup_z = b["z"]
    if CUP_Z_OVERRIDE is not None:
        cup_z = CUP_Z_OVERRIDE
        log["z_override"] = {"visual_z": b["z"], "used_z": cup_z}

    # 2) 粗定位：移到杯心正上方接近位（XY 精度厘米级即可，伺服会闭环修正）
    appr = move_to_approach(b["x"], b["y"], cup_z)
    log["approach"] = {"success": appr.get("success"), "ik_error_mm": appr.get("ik_error_mm")}
    if not appr.get("success"):
        return {"success": False, "stage": "approach", "error": appr.get("error"), "log": log}

    # 3+4) 进入观察位：门型后退 + 降到示范抓取高度（几何前提）
    obs = _enter_observe()
    log["enter_observe"] = obs
    if not obs.get("success"):
        return {"success": False, "stage": obs.get("stage", "observe"),
                "error": obs.get("error"), "log": log}

    # 5) 腕相机像素伺服对心：闭环把杯心调回完美示范像素 (u0,v0)
    sv = servo_align()
    log["servo_align"] = sv
    if not sv.get("success"):
        return {"success": False, "stage": "servo", "error": sv.get("error"), "log": log}

    # 6) 张开夹爪 → 门型前进还原示范抓取几何（杯心落在两指正中间）
    op = _set_gripper(RELEASE_OPENNESS)
    log["open_gripper"] = round(op, 2)
    adv = _exit_observe()
    log["exit_observe"] = adv
    if not adv.get("success"):
        return {"success": False, "stage": "advance", "error": adv.get("error"), "log": log}

    # 7) 夹紧 → 抬升
    # 7.0) 最终下降：示范 GRASP_Z 偏高，夹紧前再下 GRASP_FINAL_DESCEND 让咬合更靠杯身下部
    from . import GRASP_FINAL_DESCEND
    cur_d = list(forward_kinematics(_read_joints_raw()))
    mv_d = _move_to_xyz((cur_d[0], cur_d[1], cur_d[2] - GRASP_FINAL_DESCEND), keep_orientation=False)
    log["final_descend"] = {"success": mv_d.get("success"), "delta_m": GRASP_FINAL_DESCEND,
                            "ik_error_mm": mv_d.get("ik_error_mm")}
    if not mv_d.get("success"):
        return {"success": False, "stage": "final_descend", "error": mv_d.get("error"), "log": log}

    gp = _set_gripper(100.0 - GRASP_STRENGTH)
    log["grip"] = {"gripper_pos": round(gp, 2), "gripping": gp < 50}
    cur = list(forward_kinematics(_read_joints_raw()))
    mv_up = _move_to_xyz((cur[0], cur[1], cur[2] + LIFT_HEIGHT), keep_orientation=False)
    log["lift"] = {"success": mv_up.get("success"), "ik_error_mm": mv_up.get("ik_error_mm")}
    if not mv_up.get("success"):
        return {"success": False, "stage": "lift", "error": mv_up.get("error"), "log": log}

    return {"success": True, "message": f"成功抓取 {object_name}", "log": log}


@mcp.tool(
    name="calibrate_grasp_offset_base",
    description=(
        "标定末端系固定抓取偏移（一次性）。"
        "操作前请【手动把机械臂调到成功夹住目标物体的姿态，且目标在相机视野内】。"
        "读取末端FK(含朝向)和目标base坐标，计算末端系偏移并保存。"
        "object_name 目标类别（默认 cup）。"
    ),
)
def calibrate_grasp_offset_base(object_name: str = "cup") -> dict[str, Any]:
    import yaml
    import numpy as np
    from pathlib import Path
    from . import GRASP_OFFSET_BASE_PATH, CONFIG_DIR
    from .handeye import cup_position_base
    from .kinematics import forward_kinematics_matrix

    joints = _read_joints_raw()
    T_ee = forward_kinematics_matrix(joints)
    ee = (T_ee[0, 3], T_ee[1, 3], T_ee[2, 3])
    R_ee = T_ee[:3, :3]

    cup = cup_position_base()
    if not cup.get("success") or cup.get("count", 0) == 0:
        return {"success": False, "error": "未检测到目标或未手眼标定", "detail": cup}
    b = cup["cups"][0]["base_xyz"]

    # 末端系偏移：把 base 系向量 (ee - cup) 转到末端坐标系
    offset_ee = R_ee.T @ (np.array(ee) - np.array([b["x"], b["y"], b["z"]]))

    Path(CONFIG_DIR).mkdir(parents=True, exist_ok=True)
    with open(GRASP_OFFSET_BASE_PATH, "w") as f:
        yaml.safe_dump({
            "GRASP_OFFSET_EE": [round(float(v), 4) for v in offset_ee],
            "GRASP_R_EE": [[round(float(v), 6) for v in row] for row in R_ee],
        }, f)

    return {
        "success": True,
        "ee_base_xyz": [round(v, 4) for v in ee],
        "cup_base_xyz": [b["x"], b["y"], b["z"]],
        "GRASP_OFFSET_EE": [round(float(v), 4) for v in offset_ee],
        "GRASP_R_EE": R_ee.tolist(),
        "saved_to": GRASP_OFFSET_BASE_PATH,
        "note": "重启 server 后 pick_cup 自动使用该偏移",
    }
