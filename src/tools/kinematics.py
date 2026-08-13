"""
正运动学（FK）封装：关节角度 → 末端执行器 XYZ。

依赖 LeRobot 内置的 RobotKinematics（底层 placo），
通过 URDF 模型计算 gripper_frame_link 在 base_link 坐标系下的位姿。

使用方式:
    fk = get_fk_solver()              # 获取单例
    x, y, z = fk([0, -90, 90, 0, 0, 0])  # 传入 6 个关节角度(度)，得到 XYZ(米)
"""

import logging
from typing import Sequence

import numpy as np
from lerobot.model.kinematics import RobotKinematics

from . import EE_FRAME, FK_JOINT_NAMES, URDF_PATH

logger = logging.getLogger(__name__)

_fk_solver: RobotKinematics | None = None


def get_fk_solver() -> RobotKinematics:
    """返回 RobotKinematics 单例，首次调用时加载 URDF。"""
    global _fk_solver
    if _fk_solver is None:
        logger.info("Loading URDF: %s", URDF_PATH)
        _fk_solver = RobotKinematics(
            urdf_path=URDF_PATH,
            target_frame_name=EE_FRAME,
            joint_names=list(FK_JOINT_NAMES),
        )
        logger.info("FK solver ready.")
    return _fk_solver


def forward_kinematics(joint_angles: Sequence[float]) -> tuple[float, float, float]:
    """
    计算末端执行器（夹爪尖端）的 XYZ 坐标。

    Args:
        joint_angles: 6 个关节角度（度），顺序:
            shoulder_pan, shoulder_lift, elbow_flex,
            wrist_flex, wrist_roll, gripper

    Returns:
        (x, y, z) 坐标，单位是米，原点为底座中心
    """
    fk = get_fk_solver()
    pose_4x4 = fk.forward_kinematics(np.array(joint_angles, dtype=float))
    x, y, z = pose_4x4[0, 3], pose_4x4[1, 3], pose_4x4[2, 3]
    return round(float(x), 4), round(float(y), 4), round(float(z), 4)


def forward_kinematics_matrix(joint_angles: Sequence[float]) -> np.ndarray:
    """返回末端在 base 系下的完整 4×4 位姿矩阵（含旋转）。"""
    fk = get_fk_solver()
    return fk.forward_kinematics(np.array(joint_angles, dtype=float))


def marker_position_base(
    joint_angles: Sequence[float],
    marker_offset: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[float, float, float]:
    """计算贴在夹爪上的标记点在 base 系下的坐标。

    标记点相对夹爪末端坐标系有一个固定偏移 marker_offset(米)，
    需用当前姿态的旋转矩阵把偏移旋转到 base 系再叠加。

    Args:
        joint_angles: 6 个关节角度（度）
        marker_offset: 标记点在 gripper_frame_link 坐标系下的偏移 (x,y,z) 米，
            默认 (0,0,0) 表示标记就在末端原点

    Returns:
        (x, y, z) base 系坐标，单位米
    """
    T = forward_kinematics_matrix(joint_angles)
    offset = np.array(marker_offset, dtype=float)
    p_base = T[:3, 3] + T[:3, :3] @ offset
    return round(float(p_base[0]), 4), round(float(p_base[1]), 4), round(float(p_base[2]), 4)


def inverse_kinematics(
    target_xyz: Sequence[float],
    current_joint_angles: Sequence[float],
    keep_orientation: bool = False,
    max_iters: int = 30,
) -> tuple[list[float], float]:
    """求解让末端到达目标 XYZ 的关节角度（硬件原始角，度）。

    Args:
        target_xyz: 目标位置 (x,y,z) base 系，单位米
        current_joint_angles: 当前 6 个关节角（度），作为 IK 初始猜测，
            使解接近当前姿态，避免机械臂大幅乱动
        keep_orientation: True 则软约束保持当前末端朝向；
            False 只约束位置（5-DOF 下更易收敛）
        max_iters: 迭代求解次数（placo 单步是局部解，多迭代收敛）

    Returns:
        (关节角列表[6个], 位置误差mm)
        关节角顺序: shoulder_pan, shoulder_lift, elbow_flex,
                    wrist_flex, wrist_roll, gripper
    """
    fk = get_fk_solver()
    q = np.array(current_joint_angles, dtype=float)

    # 构造目标位姿矩阵：保持当前朝向，只改位置
    T_target = fk.forward_kinematics(q).copy()
    T_target[:3, 3] = np.array(target_xyz, dtype=float)

    ori_w = 0.1 if keep_orientation else 0.0
    q_ik = q.copy()
    for _ in range(max_iters):
        q_ik = fk.inverse_kinematics(
            q_ik, T_target, position_weight=1.0, orientation_weight=ori_w
        )

    # 用 IK 结果 FK 校验位置误差
    T_check = fk.forward_kinematics(q_ik)
    err_mm = float(np.linalg.norm(T_check[:3, 3] - np.array(target_xyz)) * 1000)

    # 保留原夹爪角度（IK 不控制夹爪）
    result = [round(float(a), 2) for a in q_ik[:5]] + [round(float(q[5]), 2)]
    return result, round(err_mm, 2)
