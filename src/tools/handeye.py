"""
手眼标定 MCP 工具（Eye-to-Hand, 3D-3D 点对齐）+ 坐标转换。

标定流程（由 nanobot 驱动）:
  1. hand_eye_reset()                    清空已采集点
  2. move_arm({...}) 移到某位置(夹爪标记在相机视野内)
  3. hand_eye_capture()                  采集一组对应点(base FK + camera 深度)
  4. 重复 2~3，至少 4 个差异较大的位置
  5. hand_eye_solve()                    求解并保存 T_base_camera，返回 RMSE

标定完成后:
  cup_position_base()                    检测纸杯并转到 base 坐标（Phase 2+3+4）
"""

import time
from typing import Any

import numpy as np

from . import (
    CUP_CLASS_ID,
    FK_JOINT_NAMES,
    MARKER_HSV_HIGH,
    MARKER_HSV_LOW,
    MARKER_OFFSET,
    mcp,
)
from .calibration import (
    camera_to_base,
    load_hand_eye,
    save_hand_eye,
    umeyama_rigid,
)
from .kinematics import marker_position_base
from .robot import get_robot

# 采集缓冲: 每项 {"base":[x,y,z], "camera":[x,y,z]}
_points: list[dict[str, list[float]]] = []


def _read_joint_angles() -> list[float]:
    robot = get_robot()
    obs = robot.get_observation()
    return [round(float(obs.get(f"{j}.pos", 0.0)), 2) for j in FK_JOINT_NAMES]


@mcp.tool(
    name="hand_eye_reset",
    description="清空手眼标定已采集的对应点，开始一次新的标定采集。",
)
def hand_eye_reset() -> dict[str, Any]:
    _points.clear()
    return {"success": True, "count": 0, "message": "已清空标定点"}


@mcp.tool(
    name="hand_eye_capture",
    description=(
        "采集一组手眼标定对应点：读取当前关节角用 FK 算出夹爪标记点的 base 坐标，"
        "同时用深度相机检测彩色标记点的 camera 坐标。"
        "调用前请确保夹爪彩色标记在相机视野内。至少采集 4 组不同位置的点。"
    ),
)
def hand_eye_capture() -> dict[str, Any]:
    from .camera import get_camera
    from .detector import detect_color_marker

    # base 坐标：FK + 标记偏移
    joints = _read_joint_angles()
    bx, by, bz = marker_position_base(joints, MARKER_OFFSET)

    # camera 坐标：拍照 → HSV 检测标记 → 深度 → 去投影
    cam = get_camera()
    color_img, depth_frame = cam.capture()
    marker = detect_color_marker(color_img, MARKER_HSV_LOW, MARKER_HSV_HIGH)
    if marker is None:
        return {
            "success": False,
            "error": "相机未检测到彩色标记，检查标记颜色/HSV阈值/是否在视野内",
            "count": len(_points),
        }
    u, v = marker["center"]
    depth_m = cam.get_depth_m(depth_frame, u, v)
    if depth_m <= 0:
        return {
            "success": False,
            "error": "标记点深度无效（空洞），换个角度重试",
            "count": len(_points),
        }
    cx, cy, cz = cam.deproject(u, v, depth_m)

    _points.append({"base": [bx, by, bz], "camera": [cx, cy, cz]})
    return {
        "success": True,
        "count": len(_points),
        "base_xyz": [bx, by, bz],
        "camera_xyz": [round(cx, 4), round(cy, 4), round(cz, 4)],
        "pixel": [u, v],
        "message": f"已采集第 {len(_points)} 组点" + ("，可以求解了" if len(_points) >= 4 else "，至少还需 %d 组" % (4 - len(_points))),
    }


@mcp.tool(
    name="hand_eye_solve",
    description=(
        "用已采集的对应点求解手眼变换矩阵 T_base_camera（Umeyama 刚性对齐），"
        "保存到 config/hand_eye.yaml，并返回拟合误差 RMSE（米）。至少需要 4 组点。"
    ),
)
def hand_eye_solve() -> dict[str, Any]:
    if len(_points) < 4:
        return {"success": False, "error": f"至少需要 4 组点，当前 {len(_points)} 组"}

    src = np.array([p["camera"] for p in _points], dtype=float)  # 相机系
    dst = np.array([p["base"] for p in _points], dtype=float)    # 基座系
    T, rmse = umeyama_rigid(src, dst)
    path = save_hand_eye(T, rmse, len(_points))

    return {
        "success": True,
        "n_points": len(_points),
        "rmse_m": round(rmse, 5),
        "rmse_mm": round(rmse * 1000, 2),
        "T_base_camera": [[round(float(v), 5) for v in row] for row in T],
        "saved_to": path,
        "quality": "好" if rmse < 0.01 else ("一般" if rmse < 0.03 else "差，建议重新采集"),
    }


@mcp.tool(
    name="hand_eye_status",
    description="查询手眼标定状态：已采集点数、是否已保存标定矩阵。",
)
def hand_eye_status() -> dict[str, Any]:
    T = load_hand_eye()
    return {
        "success": True,
        "collected_points": len(_points),
        "calibrated": T is not None,
    }


@mcp.tool(
    name="cup_position_base",
    description=(
        "检测纸杯并输出其在机械臂 base 坐标系下的三维位置（米）。"
        "内部流程：YOLO 检测纸杯 → 深度恢复相机系坐标 → 手眼矩阵转换到 base 系。"
        "需先完成手眼标定（hand_eye_solve）。这是 Phase 2+3+4 的合并工具。"
    ),
)
def cup_position_base() -> dict[str, Any]:
    from .camera import get_camera
    from .detector import detect_cups

    T = load_hand_eye()
    if T is None:
        return {"success": False, "error": "尚未标定，请先完成 hand_eye_solve"}

    cam = get_camera()
    color_img, depth_frame = cam.capture()
    dets = detect_cups(color_img)

    cups = []
    for d in dets:
        u, v = d["center"]
        depth_m = cam.get_depth_m(depth_frame, u, v)
        if depth_m <= 0:
            continue
        cxyz = np.array(cam.deproject(u, v, depth_m))
        bxyz = camera_to_base(T, cxyz)
        cups.append({
            "conf": d["conf"],
            "pixel": {"u": u, "v": v},
            "camera_xyz": {"x": round(float(cxyz[0]), 4), "y": round(float(cxyz[1]), 4), "z": round(float(cxyz[2]), 4)},
            "base_xyz": {"x": round(float(bxyz[0]), 4), "y": round(float(bxyz[1]), 4), "z": round(float(bxyz[2]), 4)},
        })

    return {
        "success": True,
        "count": len(cups),
        "cups": cups,
        "frame": "base",
        "class_id": CUP_CLASS_ID,
        "timestamp": time.time(),
    }
