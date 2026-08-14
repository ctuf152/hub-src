#!/usr/bin/env python
"""
MCP Robot Arm Server — 基础版入口（仅基础控臂工具）。

只注册基础工具：
    get_state / move_joint / move_arm / grip / release / home / disconnect
    save_waypoint / goto_waypoint / list_waypoints / delete_waypoint（路点管理）
    capture_image（USB RGB 相机抓帧）

不导入 vision/handeye/grasp/wrist_cam
（这些依赖 RealSense / YOLO，链路验证阶段先跳过）。

用法:
    conda activate lerobotEnv
    python server_basic.py
"""

import logging

# ---- 导入工具模块（触发 @mcp.tool 注册） ----
import tools.state        # noqa: F401  get_state
import tools.motion       # noqa: F401  move_joint, move_arm
import tools.gripper      # noqa: F401  grip, release
import tools.control      # noqa: F401  home, disconnect
import tools.waypoints    # noqa: F401  save_waypoint, goto_waypoint, list_waypoints, delete_waypoint
import tools.usb_camera   # noqa: F401  capture_image

from tools import MCP_HOST, MCP_PORT, mcp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger("server_basic")

if __name__ == "__main__":
    logger.info(f"MCP Robot Arm Server (basic) -> {MCP_HOST}:{MCP_PORT}")
    mcp.run(transport="sse")
