#!/usr/bin/env python
"""
MCP Robot Arm Server — 入口。

只负责启动 SSE 传输层，所有工具分散在 tools/ 目录下各自注册。
启动后 nanobot 通过 config.json 中的 mcpServers.robotArm 自动发现工具。

用法:
    conda activate lerobotEnv
    python server.py
"""

import logging

# ---- 导入工具模块（触发 @mcp.tool 注册） ----
import tools.state     # noqa: F401  get_state
import tools.motion    # noqa: F401  move_joint, move_arm
import tools.gripper   # noqa: F401  grip, release
import tools.control   # noqa: F401  home, disconnect
import tools.vision    # noqa: F401  get_ee_position, detect
import tools.handeye   # noqa: F401  hand_eye_*, cup_position_base
import tools.grasp     # noqa: F401  move_to_xyz, move_to_approach, grasp_sequence, pick_cup
import tools.wrist_cam # noqa: F401  wrist_detect_cup
import tools.waypoints # noqa: F401  save/goto/list/delete_waypoint

from tools import MCP_HOST, MCP_PORT, mcp

# ---- 日志 ----
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger("server")

if __name__ == "__main__":
    logger.info(f"MCP Robot Arm Server → {MCP_HOST}:{MCP_PORT}")
    mcp.run(transport="sse")
