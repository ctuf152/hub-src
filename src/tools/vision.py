"""
视觉与运动学 MCP 工具：末端位置查询（FK）、纸杯检测（YOLO + 深度恢复3D）。

后续会扩展: calibrate_hand_eye(手眼标定), cup_position_base(坐标转换)
"""

import time
from typing import Any

from . import mcp
from .kinematics import forward_kinematics
from .robot import get_robot


@mcp.tool(
    name="get_ee_position",
    description=(
        "获取机械臂末端执行器（夹爪尖端）当前的三维空间坐标。"
        "返回 base_link 坐标系下的 (x, y, z)，单位：米。"
        "同时返回 6 个关节的当前角度（度）和夹爪开合度。"
    ),
)
def get_ee_position() -> dict[str, Any]:
    robot = get_robot()
    obs = robot.get_observation()

    # 读取 6 个关节当前角度
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    joint_angles = []
    for j in joint_names:
        val = obs.get(f"{j}.pos", 0.0)
        joint_angles.append(round(float(val), 2))

    # 正运动学计算末端 XYZ
    x, y, z = forward_kinematics(joint_angles)

    return {
        "success": True,
        "position": {
            "x": x,  # 前后(米)，前为正
            "y": y,  # 左右(米)，左为正
            "z": z,  # 高度(米)，上为正
        },
        "joints_deg": {
            "shoulder_pan": joint_angles[0],
            "shoulder_lift": joint_angles[1],
            "elbow_flex": joint_angles[2],
            "wrist_flex": joint_angles[3],
            "wrist_roll": joint_angles[4],
            "gripper": joint_angles[5],
        },
        "gripper_open": joint_angles[5] > 50,  # 夹爪 0=闭, 100=开
        "timestamp": time.time(),
    }


@mcp.tool(
    name="detect",
    description=(
        "用固定深度相机拍照，YOLOv8n 检测目标物体，并用深度恢复其三维坐标。"
        "object_name 指定要检测的物体类别名（COCO 类别，如 'cup'、'bottle'、'apple'）；"
        "留空则返回画面中所有检测到的物体。"
        "返回相机坐标系下每个物体的 (X,Y,Z)（米）、像素中心 (u,v)、类别名、置信度。"
        "注意：这里是【相机坐标系】，转换到机械臂 base 需要手眼标定矩阵（用 cup_position_base 可直接得到 base 系）。"
    ),
)
def detect(object_name: str = "") -> dict[str, Any]:
    from .camera import get_camera
    from .detector import detect as run_detect, resolve_class_id

    # 解析类别名 → class_id
    class_id = None
    if object_name:
        class_id = resolve_class_id(object_name)
        if class_id is None:
            from .detector import class_names
            return {
                "success": False,
                "error": f"未知物体类别 '{object_name}'",
                "available_classes": class_names(),
            }

    cam = get_camera()
    color_img, depth_frame = cam.capture()

    dets = run_detect(color_img, class_id=class_id)

    # 保存标注快照，便于返回图片
    snapshot_path = ""
    try:
        import cv2
        annotated = color_img.copy()
        for d in dets:
            x1, y1, x2, y2 = (int(round(v)) for v in d["bbox"])
            u, v = (int(round(c)) for c in d["center"])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(annotated, (u, v), 4, (0, 0, 255), -1)
            cv2.putText(annotated, f"{d['class_name']} {d['conf']:.2f}", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        snapshot_path = "/home/ctuf/.nanobot/workspace/detect_snapshot.jpg"
        cv2.imwrite(snapshot_path, annotated)
    except Exception:
        snapshot_path = ""

    objects = []
    for d in dets:
        u, v = d["center"]
        depth_m = cam.get_depth_m(depth_frame, u, v)
        if depth_m <= 0:
            # 深度空洞，跳过（无法恢复 3D）
            objects.append({
                "class_name": d["class_name"],
                "conf": d["conf"],
                "pixel": {"u": u, "v": v},
                "bbox": d["bbox"],
                "camera_xyz": None,
                "depth_valid": False,
            })
            continue
        X, Y, Z = cam.deproject(u, v, depth_m)
        objects.append({
            "class_name": d["class_name"],
            "conf": d["conf"],
            "pixel": {"u": u, "v": v},
            "bbox": d["bbox"],
            "camera_xyz": {
                "x": round(X, 4),
                "y": round(Y, 4),
                "z": round(Z, 4),
            },
            "depth_valid": True,
        })

    return {
        "success": True,
        "query": object_name or "all",
        "count": len(objects),
        "objects": objects,
        "intrinsics": cam.intrinsics_dict(),
        "frame": "camera",
        "image_path": snapshot_path,
        "timestamp": time.time(),
    }

