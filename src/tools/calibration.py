"""
手眼标定核心：3D-3D 刚性变换求解（Umeyama/Kabsch）+ 结果持久化。

Eye-to-Hand 场景:
  - 相机固定，观察机械臂工作区
  - 采集 N 组对应点:
        相机系坐标 Pc  (深度相机测量夹爪标记点)
        基座系坐标 Pb  (FK 算出的夹爪标记点)
  - 求解刚性变换  Pb = R·Pc + t   即 4×4 矩阵 T_base_camera

用途（Phase 4）:
  cup_base = T_base_camera @ cup_camera
"""

import logging
from pathlib import Path

import numpy as np
import yaml

from . import HAND_EYE_PATH, CONFIG_DIR

logger = logging.getLogger(__name__)


def umeyama_rigid(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float]:
    """求 src → dst 的最优刚性变换（无缩放）。

    Args:
        src: (N,3) 源点（相机系）
        dst: (N,3) 目标点（基座系）

    Returns:
        (T 4×4, rmse)  使得 dst ≈ R·src + t
    """
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    assert src.shape == dst.shape and src.shape[1] == 3
    n = src.shape[0]

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    # 交叉协方差矩阵
    H = src_c.T @ dst_c / n
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = mu_dst - R @ mu_src

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    # 计算拟合残差 RMSE
    proj = (R @ src.T).T + t
    rmse = float(np.sqrt(np.mean(np.sum((proj - dst) ** 2, axis=1))))
    return T, rmse


def save_hand_eye(T: np.ndarray, rmse: float, n_points: int, path: str = HAND_EYE_PATH) -> str:
    """保存 T_base_camera 到 yaml。"""
    Path(CONFIG_DIR).mkdir(parents=True, exist_ok=True)
    data = {
        "T_base_camera": [[float(v) for v in row] for row in T],
        "rmse_m": round(float(rmse), 5),
        "n_points": int(n_points),
    }
    with open(path, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)
    logger.info("Saved hand-eye matrix to %s (rmse=%.4fm)", path, rmse)
    return path


def load_hand_eye(path: str = HAND_EYE_PATH) -> np.ndarray | None:
    """加载 T_base_camera，未标定时返回 None。"""
    if not Path(path).exists():
        return None
    with open(path) as f:
        data = yaml.safe_load(f)
    return np.array(data["T_base_camera"], dtype=float)


def camera_to_base(T_base_camera: np.ndarray, point_cam: np.ndarray) -> np.ndarray:
    """把相机系 3D 点转到基座系。point_cam: (3,) 米。"""
    p = np.array([point_cam[0], point_cam[1], point_cam[2], 1.0], dtype=float)
    return (T_base_camera @ p)[:3]
