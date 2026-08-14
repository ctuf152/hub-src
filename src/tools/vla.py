"""
VLA 策略执行工具：相机 + smolvla → 6 维动作 → SO-101 臂动。

链路：global/wrist 相机帧 + 当前关节角 → smolvla_base 推理 → 6 维动作 → send_action。

这是「链路验证」工具：smolvla_base 未微调，动作不保证语义正确，仅验证数据流能通。
执行在后台线程运行，vla_run_policy 调用后立即返回，用 vla_get_execution_status 轮询进度。

说明：
  - 模型/相机/机械臂都是单例，与 server_basic 共用 COM9 和 USB 相机，二者只能运行其一。
  - select_action 内部维护动作队列：第 1 步真正推理生成整段动作(50 步)，
    后续步直接出队（不再重复用新帧推理），这是 lerobot 的标准开环控制方式。
"""

import logging
import os
import threading
import time
from typing import Any

import cv2
import numpy as np
import torch

from . import GRIPPER, JOINT_LIMITS, JOINTS, mcp
from .robot import get_robot
from .usb_camera import get_global_camera, get_wrist_camera

logger = logging.getLogger(__name__)

# ---- 模型懒加载单例 ----
_policy = None
_preprocessor = None
_postprocessor = None
_model_lock = threading.Lock()

# ---- 执行状态 ----
# phase: idle -> loading_model -> connecting_robot -> running -> done/error/stopped
_exec = {
    "running": False,
    "phase": "idle",
    "step": 0,
    "total_steps": 0,
    "last_error": None,
    "last_action": None,
    "dry_run": False,
}
_state_lock = threading.Lock()
_stop_event = threading.Event()
_exec_thread = None

STEP_INTERVAL = 0.2  # 每步间隔(秒)
MAX_STEPS = 50       # 单次运行最大步数（防止失控）


def _set_exec(**kwargs) -> None:
    with _state_lock:
        _exec.update(kwargs)


def _snapshot() -> dict:
    with _state_lock:
        snap = dict(_exec)
    snap["thread_alive"] = bool(_exec_thread is not None and _exec_thread.is_alive())
    return snap


def _load_model():
    """加载 smolvla 模型与前后处理器（线程安全，仅一次）。"""
    global _policy, _preprocessor, _postprocessor
    with _model_lock:
        if _policy is not None:
            return _policy, _preprocessor, _postprocessor

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.smolvla import SmolVLAPolicy

        logger.info("加载 smolvla_base ...")
        _policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
        _preprocessor, _postprocessor = make_pre_post_processors(
            _policy.config, "lerobot/smolvla_base"
        )
        logger.info("smolvla_base 加载完成")
        return _policy, _preprocessor, _postprocessor


def _to_chw(img_bgr: np.ndarray) -> torch.Tensor:
    """BGR uint8 [H,W,3] → RGB float [3,H,W]，取值 [0,1]。"""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(np.ascontiguousarray(img_rgb)).float() / 255.0
    return t.permute(2, 0, 1).contiguous()


def _infer(policy, preprocessor, postprocessor, state, img_global, img_wrist, task) -> np.ndarray:
    """一次推理：图 + 状态 + 指令 → 6 维动作（numpy）。"""
    obs = {
        "observation.state": torch.tensor(state, dtype=torch.float32),  # [6]
        "observation.images.camera1": _to_chw(img_global),             # 全局相机
        "observation.images.camera2": _to_chw(img_wrist),              # 腕部相机
        "observation.images.camera3": _to_chw(img_global),             # 第三路复用全局
        "task": task,
    }
    batch = preprocessor(obs)
    with torch.inference_mode():
        action = policy.select_action(batch)
    action = postprocessor(action)
    return action.detach().cpu().numpy()[0].astype(float)


def _action_to_dict(action: np.ndarray) -> dict[str, float]:
    """6 维动作数组 → {关节.pos: 值}，并夹到关节限位内（安全网）。"""
    d = {}
    for i, j in enumerate(JOINTS):
        lo, hi = JOINT_LIMITS[j]
        d[f"{j}.pos"] = float(max(lo, min(hi, action[i])))
    d[f"{GRIPPER}.pos"] = float(max(0.0, min(100.0, action[5])))
    return d


def _run_policy_loop(task: str, steps: int, dry_run: bool) -> None:
    try:
        _set_exec(phase="loading_model")
        logger.info("加载 smolvla_base 模型 ...")
        policy, preprocessor, postprocessor = _load_model()

        if _stop_event.is_set():
            _set_exec(phase="stopped")
            return

        _set_exec(phase="connecting_robot")
        logger.info("连接机械臂与相机 ...")
        robot = get_robot()
        global_cam = get_global_camera()
        wrist_cam = get_wrist_camera()

        if _stop_event.is_set():
            _set_exec(phase="stopped")
            return

        policy.reset()
        _set_exec(phase="running", step=0, total_steps=steps, last_error=None, dry_run=dry_run)
        _stop_event.clear()
        logger.info("开始执行策略：task=%s steps=%d dry_run=%s", task, steps, dry_run)

        for i in range(steps):
            if _stop_event.is_set():
                logger.info("收到停止信号，退出执行")
                _set_exec(phase="stopped")
                break

            img_global = global_cam.capture()
            img_wrist = wrist_cam.capture()

            obs = robot.get_observation()
            state = [float(obs.get(f"{j}.pos", 0.0)) for j in JOINTS + [GRIPPER]]

            action = _infer(policy, preprocessor, postprocessor, state, img_global, img_wrist, task)
            action_dict = _action_to_dict(action)

            if dry_run:
                logger.info("[dry_run] 第 %d 步动作(未下发): %s", i + 1, action_dict)
            else:
                robot.send_action(action_dict)

            _set_exec(step=i + 1, last_action=action.tolist())
            time.sleep(STEP_INTERVAL)

    except Exception as e:
        logger.exception("VLA 执行失败")
        _set_exec(phase="error", last_error=str(e))
    finally:
        with _state_lock:
            _exec["running"] = False
            if _exec["phase"] not in ("error", "stopped"):
                _exec["phase"] = "done"


@mcp.tool(
    name="vla_run_policy",
    description=(
        "运行 smolvla 策略：抓全局/腕相机帧 + 读当前关节角 → 推理出 6 维动作 → 发送给机械臂。"
        "本工具阻塞直到执行完成并返回最终状态（phase/last_action/last_error），无需轮询。"
        "参数: task 任务指令；steps 执行步数(默认10，上限50)；dry_run=true 只推理不下发动作(安全测试)。"
    ),
)
def vla_run_policy(
    task: str = "Pick up the cup",
    steps: int = 10,
    dry_run: bool = False,
    wait: bool = True,
) -> dict:
    global _exec_thread

    if _snapshot()["running"]:
        return {"success": False, "error": "已有策略在运行，先 vla_stop 再重试"}

    steps = max(1, min(int(steps), MAX_STEPS))

    # 提交瞬间即标记运行中，避免加载模型阶段状态误报为「未执行」
    _set_exec(
        running=True,
        phase="loading_model",
        step=0,
        total_steps=steps,
        last_error=None,
        last_action=None,
        dry_run=bool(dry_run),
    )

    _exec_thread = threading.Thread(
        target=_run_policy_loop, args=(task, steps, bool(dry_run)), daemon=True
    )
    _exec_thread.start()

    if wait:
        # 阻塞直到策略执行结束，返回最终状态（含 phase/last_action/last_error）
        _exec_thread.join()
        return {"success": True, **_snapshot()}

    return {"success": True, "task": task, "steps": steps, "dry_run": bool(dry_run)}


@mcp.tool(
    name="vla_stop",
    description="停止正在运行的 smolvla 策略执行。",
)
def vla_stop() -> dict:
    _stop_event.set()
    _set_exec(phase="stopped")
    return {"success": True, "running": _snapshot()["running"]}


@mcp.tool(
    name="vla_get_execution_status",
    description=(
        "查询 smolvla 策略执行状态：phase(idle/loading_model/connecting_robot/running/done/error/stopped)、"
        "running、step、total_steps、thread_alive、最近动作、错误信息。"
    ),
)
def vla_get_execution_status() -> dict[str, Any]:
    return _snapshot()


def _warmup_model_async() -> None:
    """服务启动后后台预热模型，避免首次 vla_run_policy 阻塞在 30~40s 的模型加载上。"""

    def _run() -> None:
        try:
            _load_model()
            logger.info("smolvla 模型预热完成")
        except Exception as e:
            # 预热失败不致命：首次 vla_run_policy 会再试一次
            logger.warning("模型预热失败（首次调用时会重试）: %s", e)

    threading.Thread(target=_run, daemon=True).start()


# 导入本模块即触发后台预热（server_basic.py 导入 tools.vla 时生效）
_warmup_model_async()
