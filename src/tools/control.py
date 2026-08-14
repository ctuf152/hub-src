"""
全局控制工具：归位 / 断开连接（带速度控制）。
"""

from typing import Any

from . import mcp
from .robot import disconnect_robot, smooth_move

# Home 位姿 — 手动摆好机械臂后用 get_state 采集
HOME_POSITIONS = {
    "shoulder_pan.pos": 1.54,
    "shoulder_lift.pos": -104.22,
    "elbow_flex.pos": 96.13,
    "wrist_flex.pos": 77.76,
    "wrist_roll.pos": -93.67,
    "gripper.pos": 47.94,
}


@mcp.tool(
    name="home",
    description="机械臂回到预设归位姿态（张开夹爪，各关节到校准好的 HOME 位置）。",
)
def home() -> dict[str, Any]:
    result = smooth_move(HOME_POSITIONS)
    return {"success": True, "position": result}


@mcp.tool(
    name="disconnect",
    description="安全断开机械臂并释放舵机扭矩，同时关闭深度相机。",
)
def disconnect() -> dict[str, Any]:
    ok = disconnect_robot()
    cam_closed = False
    try:
        from .camera import close_camera
        cam_closed = close_camera()
    except Exception:
        pass
    return {
        "success": True,
        "message": "已断开" if ok else "本来就没连接",
        "camera_closed": cam_closed,
    }
