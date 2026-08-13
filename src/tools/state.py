"""
状态查询工具：读取所有关节角度和夹爪位置。
"""

import time
from typing import Any

from . import GRIPPER, JOINTS, mcp
from .robot import get_robot


@mcp.tool(
    name="get_state",
    description="读取机械臂当前全部关节角度（度）和夹爪位置（0=闭, 100=开）。",
)
def get_state() -> dict[str, Any]:
    robot = get_robot()
    obs = robot.get_observation()
    joints = {}
    for j in JOINTS + [GRIPPER]:
        joints[j] = round(obs.get(f"{j}.pos", 0.0), 2)
    return {
        "joints": joints,
        "gripper_closed": joints.get(GRIPPER, 0) < 50,
        "timestamp": time.time(),
    }
