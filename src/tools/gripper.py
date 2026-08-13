"""
夹爪工具：抓取 / 释放（带速度控制）。

舵机 pos 实机语义（已按实机校正）：
    0   = 完全闭合
    100 = 完全张开
"""

from typing import Any

from . import GRIPPER, mcp
from .robot import smooth_move


@mcp.tool(
    name="grip",
    description="闭合夹爪抓取物体。strength: 0-100（默认 90），越大夹得越紧。",
)
def grip(strength: float = 90.0) -> dict[str, Any]:
    strength = max(0.0, min(100.0, strength))
    # 抓紧程度 → 舵机位置：strength 越大越闭合（pos 越小）
    pos = 100.0 - strength
    result = smooth_move({f"{GRIPPER}.pos": pos})
    actual = result.get(GRIPPER, pos)
    return {"success": True, "gripper_pos": actual, "gripping": actual < 50}


@mcp.tool(
    name="release",
    description="张开夹爪释放物体。openness: 0-100（默认 90），越大张得越开。",
)
def release(openness: float = 90.0) -> dict[str, Any]:
    openness = max(0.0, min(100.0, openness))
    # 张开程度 → 舵机位置：openness 越大越张开（pos 越大）
    pos = openness
    result = smooth_move({f"{GRIPPER}.pos": pos})
    actual = result.get(GRIPPER, pos)
    return {"success": True, "gripper_pos": actual, "gripping": actual < 50}
