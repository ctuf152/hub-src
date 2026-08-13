"""
关节运动工具：单关节 / 多关节同步控制（带速度控制）。
"""

from typing import Any

from . import GRIPPER, JOINTS, mcp
from .robot import smooth_move

VALID_JOINTS = JOINTS + [GRIPPER]

# 硬件安装方向与默认驱动相反的关节（需取反）
_FLIP_DIRECTION = {"shoulder_lift", "wrist_flex"}


@mcp.tool(
    name="move_joint",
    description="移动单个关节到目标角度（度）。关节名: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper。",
)
def move_joint(joint: str, angle: float) -> dict[str, Any]:
    if joint not in VALID_JOINTS:
        return {"error": f"未知关节 '{joint}'，有效值: {VALID_JOINTS}"}

    target = -angle if joint in _FLIP_DIRECTION else angle
    result = smooth_move({f"{joint}.pos": target})
    actual = result.get(joint, target)
    if joint in _FLIP_DIRECTION:
        actual = -actual
    return {
        "success": True,
        "joint": joint,
        "target": angle,
        "actual": actual,
    }


@mcp.tool(
    name="move_arm",
    description="同步移动多个关节。传入关节名→目标角度（度）的字典。例: {\"shoulder_pan\": 10, \"elbow_flex\": -20}。",
)
def move_arm(positions: dict[str, float]) -> dict[str, Any]:
    targets = {}
    for j, a in positions.items():
        if j in VALID_JOINTS:
            targets[f"{j}.pos"] = -a if j in _FLIP_DIRECTION else a

    if not targets:
        return {"error": "未提供有效关节名"}

    result = smooth_move(targets)
    # 翻转回用户视角
    for name in _FLIP_DIRECTION:
        if name in result:
            result[name] = -result[name]
    return {"success": True, "sent": result, "requested": positions}
