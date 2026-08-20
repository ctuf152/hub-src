"""
smolvla 本地推理脚本（不接臂、不写 MCP）。

用途：验证 smolvla_base 在本机跑通「图像 + 关节状态 + 指令 → 6 维动作」链路。

用法（在 src 目录下）：
    conda activate lerobotEnv
    python smolvla_infer.py
    python smolvla_infer.py --task "Pick up the cup" --state 0,0,0,0,0,0
    python smolvla_infer.py --image1 a.jpg --image2 b.jpg --image3 c.jpg

默认：
  - 图像：自动取 data/captures 下最近的 global_*.jpg / wrist_*.jpg；camera3 复用 camera1。
  - 状态：--state 逗号分隔 6 个数（默认全 0），顺序 = 肩pan/肩lift/肘flex/腕flex/腕roll/夹爪。
  - 指令：--task（默认 "Pick up the cup"）。

说明：
  - 这是未微调的基础模型，输出动作不保证语义正确，仅验证数据流能跑通。
  - 接臂 + 实时相机由后续 VLA Runtime 负责，不在本脚本内。
"""

import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np
import torch

# 模型权重与 tokenizer 均已本地缓存，强制离线加载，避免网络抖动导致失败。
# 如需重新联网下载，删掉下面这行即可。
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla import SmolVLAPolicy

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

CAPTURE_DIR = Path(__file__).parent.parent.parent / "data" / "captures"


def read_image(path: str) -> np.ndarray:
    """读图（用 imdecode 规避中文路径下 cv2.imread 失败），返回 BGR uint8。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图片: {path}")
    return img


def find_latest(prefix: str) -> str | None:
    files = glob.glob(str(CAPTURE_DIR / f"{prefix}_*.jpg"))
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def parse_state(s: str) -> list[float]:
    vals = [float(x) for x in s.split(",")]
    if len(vals) != 6:
        raise ValueError(f"state 需要 6 个逗号分隔的数，收到 {len(vals)} 个: {s}")
    return vals


def to_chw(img_bgr: np.ndarray) -> torch.Tensor:
    """BGR uint8 [H,W,3] → RGB float [3,H,W]，取值范围 [0,1]（SmolVLA/SigLIP 期望）。"""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(np.ascontiguousarray(img_rgb)).float() / 255.0
    return t.permute(2, 0, 1).contiguous()


def load():
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA。请确认已安装 CUDA 版 torch（torch==2.11.0+cu128）。")

    print("加载 smolvla_base ...")
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    device = next(policy.parameters()).device
    print(f"  模型设备: {device}")

    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, "lerobot/smolvla_base"
    )
    return policy, preprocessor, postprocessor


def infer(policy, preprocessor, postprocessor, state, img1, img2, img3, task):
    policy.reset()

    obs = {
        "observation.state": torch.tensor(state, dtype=torch.float32),  # [6]
        "observation.images.camera1": to_chw(img1),  # [3,H,W] float
        "observation.images.camera2": to_chw(img2),
        "observation.images.camera3": to_chw(img3),
        "task": task,
    }

    batch = preprocessor(obs)
    with torch.inference_mode():
        action = policy.select_action(batch)
    action = postprocessor(action)

    return action.detach().cpu().numpy()  # [1, 6]


def main():
    parser = argparse.ArgumentParser(description="smolvla 本地推理（不接臂）")
    parser.add_argument("--image1", default=None, help="camera1 图像路径（默认最新 global_*.jpg）")
    parser.add_argument("--image2", default=None, help="camera2 图像路径（默认最新 wrist_*.jpg）")
    parser.add_argument("--image3", default=None, help="camera3 图像路径（默认复用 image1）")
    parser.add_argument(
        "--state",
        default="0,0,0,0,0,0",
        help="逗号分隔 6 个关节角：pan,lift,elbow,wrist_flex,wrist_roll,gripper",
    )
    parser.add_argument("--task", default="Pick up the cup", help="任务指令")
    args = parser.parse_args()

    state = parse_state(args.state)

    img1_path = args.image1 or find_latest("global")
    img2_path = args.image2 or find_latest("wrist")
    img3_path = args.image3 or args.image1 or img1_path

    if img1_path is None or img2_path is None:
        raise SystemExit(
            "找不到默认图像。请用 --image1/--image2 指定，或先运行 capture_image 生成几张图。"
        )

    img1 = read_image(img1_path)
    img2 = read_image(img2_path)
    img3 = read_image(img3_path)

    print(f"输入图像: {img1_path}  {img1.shape}")
    print(f"         : {img2_path}  {img2.shape}")
    print(f"         : {img3_path}  {img3.shape}")
    print(f"输入状态: {dict(zip(JOINT_NAMES, state))}")
    print(f"任务指令: {args.task}")

    policy, preprocessor, postprocessor = load()
    action = infer(policy, preprocessor, postprocessor, state, img1, img2, img3, args.task)

    print("\n=== 模型输出 6 维动作 ===")
    for name, val in zip(JOINT_NAMES, action[0]):
        print(f"  {name:14s} {val:+.4f}")
    print("\n提示: 这是基础模型未经微调的输出，仅验证链路，不代表真实抓取动作。")


if __name__ == "__main__":
    main()
