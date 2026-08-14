"""
路点管理 MCP 工具：保存当前位姿 → 命名 → 一键归位。

使用场景:
    save_waypoint name="observe"   → 保存当前观测位
    goto_waypoint name="observe"   → 回到观测位
    list_waypoints                 → 查看所有路点
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

from . import JOINTS, GRIPPER, mcp
from .robot import get_robot, smooth_move

logger = logging.getLogger(__name__)

WAYPOINTS_FILE = str(Path(__file__).parent.parent.parent / "models" / "waypoints.json")


def _load_waypoints() -> dict[str, dict[str, float]]:
    """从 JSON 文件加载路点。"""
    if not os.path.exists(WAYPOINTS_FILE):
        return {}
    with open(WAYPOINTS_FILE, encoding="utf-8") as f:
        return json.load(f)


def _save_waypoints(waypoints: dict) -> None:
    """保存路点到 JSON 文件。"""
    os.makedirs(os.path.dirname(WAYPOINTS_FILE), exist_ok=True)
    with open(WAYPOINTS_FILE, "w", encoding="utf-8") as f:
        json.dump(waypoints, f, indent=2, ensure_ascii=False)


@mcp.tool(
    name="save_waypoint",
    description=(
        "保存当前机械臂位姿为命名路点，便于后续一键归位。"
        "会记录全部 6 个关节角度（含夹爪），持久化到 JSON 文件。"
    ),
)
def save_waypoint(name: str) -> dict[str, Any]:
    robot = get_robot()
    obs = robot.get_observation()

    joints = {}
    for jn in JOINTS + [GRIPPER]:
        joints[jn] = round(float(obs.get(f"{jn}.pos", 0.0)), 2)

    waypoints = _load_waypoints()
    waypoints[name] = joints
    _save_waypoints(waypoints)

    logger.info("路点已保存: %s → %s", name, joints)
    return {"success": True, "name": name, "joints": joints}


@mcp.tool(
    name="goto_waypoint",
    description=(
        "移动到已保存的命名路点。使用 smooth_move 平滑过渡。"
        "用 save_waypoint 保存后用此工具一键归位。"
    ),
)
def goto_waypoint(name: str) -> dict[str, Any]:
    waypoints = _load_waypoints()
    if name not in waypoints:
        return {"success": False, "error": f"路点 '{name}' 不存在", "available": list(waypoints.keys())}

    targets = {f"{jn}.pos": val for jn, val in waypoints[name].items()}
    result = smooth_move(targets)

    return {"success": True, "name": name, "position": result}


@mcp.tool(
    name="list_waypoints",
    description="列出所有已保存的命名路点及其关节角度。",
)
def list_waypoints() -> dict[str, Any]:
    waypoints = _load_waypoints()
    return {"success": True, "waypoints": waypoints, "count": len(waypoints)}


@mcp.tool(
    name="delete_waypoint",
    description="删除指定命名路点。",
)
def delete_waypoint(name: str) -> dict[str, Any]:
    waypoints = _load_waypoints()
    if name not in waypoints:
        return {"success": False, "error": f"路点 '{name}' 不存在"}

    del waypoints[name]
    _save_waypoints(waypoints)
    return {"success": True, "name": name, "message": "已删除"}
