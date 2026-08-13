"""
机械臂连接单例（线程安全 + 自动清理 + 速度控制）。
"""

import atexit
import logging
import threading
import time

from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

from . import ROBOT_ID, ROBOT_PORT

logger = logging.getLogger(__name__)

_robot: SOFollower | None = None
_lock = threading.Lock()

# 速度控制：步间间隔（秒），越小越快
STEP_DELAY = 0.03

# 每次移动的最大步数（防止卡死）
MAX_STEPS = 100

# ---- 闭环收敛参数（补偿低 P 增益下的重力下垂 / 读取过早）----
SETTLE_DELAY = 0.15      # 每轮发指令后的沉降等待(秒)，让舵机爬到位并稳定
CONVERGE_TOL = 0.5       # 收敛容差(度)，各关节误差小于此值视为到位
MAX_CONVERGE_ROUNDS = 8  # 最大闭环补发轮数
CONVERGE_GAIN = 0.6      # 过冲补偿增益：命令 += 增益×(目标−实际)
MAX_COMPENSATION = 12.0  # 单关节相对目标的最大累积补偿(度)，防止发散/撞限位


def get_robot() -> SOFollower:
    """延迟连接，返回单例。首次调用时自动校准。"""
    global _robot
    if _robot is not None and _robot.is_connected:
        return _robot

    with _lock:
        if _robot is not None and _robot.is_connected:
            return _robot
        logger.info(f"Connecting to {ROBOT_PORT} (id={ROBOT_ID}) ...")
        config = SOFollowerRobotConfig(port=ROBOT_PORT, id=ROBOT_ID, use_degrees=True)
        _robot = SOFollower(config)
        _robot.connect(calibrate=True)
        logger.info("Robot connected & calibrated.")
        return _robot


def disconnect_robot() -> bool:
    """安全断开机械臂。返回是否执行了断开。"""
    global _robot
    with _lock:
        if _robot is None or not _robot.is_connected:
            return False
        try:
            _robot.disconnect()
            logger.info("Robot disconnected.")
        except Exception as e:
            logger.warning(f"Error during disconnect: {e}")
        finally:
            _robot = None
    return True


def smooth_move(targets: dict[str, float], delay: float | None = None) -> dict[str, float]:
    """分段步进移动到目标位置，控制速度。

    Args:
        targets: {关节名: 目标角度}，如 {"shoulder_pan.pos": 10.0}
        delay: 步间延迟秒数，默认 STEP_DELAY

    Returns:
        最终到达的位置
    """
    if delay is None:
        delay = STEP_DELAY

    robot = get_robot()

    # 读取当前全部位置
    obs = robot.get_observation()
    current = {}
    for key in targets:
        current[key] = obs.get(key, 0.0)

    # 找最大差值，决定步数
    max_diff = max(abs(targets[k] - current[k]) for k in targets)
    steps = min(MAX_STEPS, max(1, int(max_diff / 2.0)))  # 每步约 2 度

    for i in range(1, steps + 1):
        frac = i / steps
        intermediate = {}
        for key in targets:
            intermediate[key] = current[key] + (targets[key] - current[key]) * frac
        robot.send_action(intermediate)
        if i < steps:
            time.sleep(delay)

    # 确保最终位置精确
    robot.send_action(targets)

    # ---- 闭环过冲补偿：消除低 P 增益下的重力下垂稳态误差 ----
    # 关键：重发相同 target 无效（平衡点不变）。必须让命令故意超过目标，
    # command = target + gain×(target − 实际)，逐轮累积把舵机顶到真实目标。
    command = dict(targets)
    final_obs = {}
    for _ in range(MAX_CONVERGE_ROUNDS):
        time.sleep(SETTLE_DELAY)
        final_obs = robot.get_observation()
        max_err = max(abs(targets[k] - final_obs.get(k, targets[k])) for k in targets)
        if max_err <= CONVERGE_TOL:
            break
        # 过冲补偿：命令累加残差，并限幅防止发散/撞限位
        for k in targets:
            err = targets[k] - final_obs.get(k, targets[k])
            comp = command[k] + err * CONVERGE_GAIN
            lo, hi = targets[k] - MAX_COMPENSATION, targets[k] + MAX_COMPENSATION
            command[k] = max(lo, min(hi, comp))
        robot.send_action(command)

    # 返回实际位置
    result = {}
    for key in targets:
        name = key.removesuffix(".pos")
        result[name] = round(final_obs.get(key, targets[key]), 2)
    return result


def _cleanup():
    disconnect_robot()


atexit.register(_cleanup)
