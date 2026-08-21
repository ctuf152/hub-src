"""
共享 MCP 实例和配置常量。

架构说明：
  - mcp:    全局唯一的 FastMCP 实例，各工具模块通过 @mcp.tool() 装饰器注册
  - 常量:   机械臂端口、关节名称等集中管理
"""

import os
from pathlib import Path

# 模型权重/分词器均已本地缓存，强制 huggingface_hub 离线加载，避免联网超时。
# 必须在任何 lerobot/huggingface_hub 导入之前设置：
# huggingface_hub 在 import 时读取该变量并缓存，之后再设 env 无效。
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from mcp.server.fastmcp import FastMCP

# ---- MCP 服务配置 ----
MCP_HOST = "127.0.0.1"
MCP_PORT = 8901

# ---- 机械臂硬件配置 ----
ROBOT_PORT = "/dev/ttyACM0"
ROBOT_ID = "follower_so100"

# ---- 关节定义 ----
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER = "gripper"
GRIPPER_CLOSED = 0.0    # 舵机 pos: 0=完全闭合
GRIPPER_OPEN = 100.0   # 舵机 pos: 100=完全张开

# ---- 运动学 / 模型 ----
URDF_PATH = str(Path(__file__).parent.parent.parent / "models" / "so101.urdf")
FK_JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
EE_FRAME = "gripper_frame_link"

# ---- 关节限位（硬件原始角，度；取自官方 URDF revolute limit）----
JOINT_LIMITS = {
    "shoulder_pan": (-110.0, 110.0),
    "shoulder_lift": (-100.0, 100.0),
    "elbow_flex": (-96.8, 96.8),
    "wrist_flex": (-95.0, 95.0),
    "wrist_roll": (-157.0, 163.0),
}

# ---- 粗定位配置 ----
APPROACH_HEIGHT = 0.08       # 接近位在目标上方的高度(米)
IK_ERROR_TOL_MM = 15.0       # IK 位置误差超此值判为不可达(毫米)
# 杯子 base 系 Z 固定值(米)。桌面平坦时杯子抓取高度恒定；
# 深度射线常穿入杯口导致 Z 偏低甚至为负，故 XY 用视觉、Z 用此常量。
# 设为 None 则使用视觉深度值。用一次良好检测的 z 或实测填入。
CUP_Z_OVERRIDE = 0.05

# ---- 抓取序列配置（Phase 8）----
GRASP_DESCEND = 0.06         # 从对齐位下降的高度(米)，到达目标抓取高度
LIFT_HEIGHT = 0.10           # 抓紧后抬升的高度(米)
GRASP_STRENGTH = 80.0        # 抓取夹力 0-100（越大越紧）
RELEASE_OPENNESS = 90.0      # 释放张开度 0-100

# ---- 相机端口范围（/dev/videoN 的 N）【手动填写此处】----
# 两个相机的 video 节点范围，闭区间 [start, end]。插拔顺序决定范围：
#   先插深度相机 → 占低位；后插普通相机 → 占高位。
# 用 `v4l2-ctl --list-devices` 查看实际分组。
DEPTH_CAM_PORT_RANGE = (2, 7)    # RealSense 深度相机占用的 video 节点范围
WRIST_CAM_PORT_RANGE = (0, 1)    # icspring 普通腕相机占用的 video 节点范围

# ---- 相机配置（Intel RealSense, Eye-to-Hand 固定安装） ----
RS_WIDTH = 640
RS_HEIGHT = 480
RS_FPS = 30

# ---- 腕上相机配置（USB RGB, Eye-in-Hand，装在夹爪上）----
# Windows 下 cv2.VideoCapture 的整数索引，直接改这里即可。
WRIST_CAM_INDEX = "/dev/video0"
WRIST_CAM_WIDTH = 640
WRIST_CAM_HEIGHT = 480

# ---- USB RGB 相机索引（Windows：cv2.VideoCapture 整数索引）----
# 用 camera_probe.py 目视确认哪个 index 是全局/腕部，然后直接改这里。
GLOBAL_CAM_INDEX = "/dev/video3"  # 全局相机（Eye-to-Hand，固定安装）
GLOBAL_CAM_WIDTH = 640
GLOBAL_CAM_HEIGHT = 480

# ---- 相机曝光：-1 = 自动曝光（默认，靠预热收敛）；>=0 时设为手动曝光（DSHOW 负值，越小越暗）----
GLOBAL_CAM_EXPOSURE = -1
WRIST_CAM_EXPOSURE = -1

# ---- YOLO 检测配置 ----
YOLO_MODEL_PATH = str(Path(__file__).parent.parent / "yolov8n.pt")
YOLO_CONF = 0.35              # 置信度阈值
CUP_CLASS_ID = 41            # COCO 数据集 "cup" 类别索引

# ---- 手眼标定配置 ----
CONFIG_DIR = Path(__file__).parent.parent.parent / "config"
HAND_EYE_PATH = str(CONFIG_DIR / "hand_eye.yaml")

# ---- 腕相机像素伺服配置（Eye-in-Hand 精抓） ----
# 像素雅可比：夹爪水平系(前/左)移动 1 米引起的杯心像素变化 [du,dv]。
# 由 calibrate_wrist_jacobian.py 标定，存 config/wrist_servo.yaml。
WRIST_SERVO_PATH = str(CONFIG_DIR / "wrist_servo.yaml")
JACOBIAN_CALIB_STEP = 0.02   # 标定时每轴试探位移(米)，小步防止杯子出视野
OBSERVE_RETREAT = 0.08       # 观察位后退距离(米)：沿夹爪前向的水平投影后退
# 伺服收敛后的前进量(米)。理论上=OBSERVE_RETREAT（还原示范几何），
# 实测前进后夹爪略偏前压杯 → 少走2cm补偿。若示范/标定重做后应调回0.08。
OBSERVE_ADVANCE = 0.05
OBSERVE_LIFT = 0.02          # 进/退时门型抬升高度(米)：抬高再平移再下降，避开重力残余画弧碰杯
# 夹爪「前向」在 gripper_frame_link 局部系中的轴【手动确认此处】。
# 实测(见 grasp_offset_base.yaml 的 GRASP_R_EE)：抓取姿态下局部 Z 轴指向 base +X(前方)，
# 局部 X 轴指向侧面 → SO101 官方 URDF 的 EE frame 前向 = 局部 Z。
EE_FORWARD_AXIS_LOCAL = (0.0, 0.0, 1.0)
# ---- 伺服循环参数 ----
# 死区须高于检测噪声底：YOLO 杯心中位数实测抖动约±8px（低于此值臂动1-2mm无法压过噪声）。
# 8px 物理上≈前后4.6mm/左右2.6mm（按当前J），对夹杯足够。
SERVO_DEADBAND_PX = 8.0      # 像素误差死区：小于此值视为对心完成
SERVO_GAIN = 0.7             # 比例增益：每轮走误差对应位移的比例（<1 防过冲震荡）
SERVO_MAX_STEP = 0.015       # 每轮最大位移(米)
SERVO_MAX_ITERS = 15         # 最大迭代轮数（防死循环）
SERVO_MAX_MISSES = 3         # 连续漏检次数上限，超过判失败（保持不动退出）
# 伺服收敛点的左向补偿(米)：>0 = 收敛姿态整体左移。实测固定爪(左侧)前推时蹭杯左壁，
# 说明示范目标偏右 → 左移补偿。通过 J 换算成像素叠加到目标 (u0,v0) 上。
SERVO_LEFT_OFFSET = 0.005
# 门型前进到抓取位后、夹紧前的最终下降量(米)。示范 GRASP_Z 偏高时用此值补偿，
# 让夹爪咬合位落在杯身更低处（实测需再下 2cm）。
GRASP_FINAL_DESCEND = 0.02
# 夹爪标记点相对 gripper_frame_link 的偏移(米)，标记贴在末端原点则为 0
MARKER_OFFSET = (0.0, 0.0, 0.0)
# 夹爪彩色标记的 HSV 阈值。优先读 config/marker_hsv.yaml（tune_marker_hsv.py 保存），
# 否则用下方默认值。格式: (H_low, S_low, V_low), (H_high, S_high, V_high)   H:0-179
MARKER_HSV_LOW = (93, 80, 60)
MARKER_HSV_HIGH = (100, 255, 255)


def _load_marker_hsv():
    """启动时从 marker_hsv.yaml 覆盖默认阈值（若存在）。"""
    global MARKER_HSV_LOW, MARKER_HSV_HIGH
    p = CONFIG_DIR / "marker_hsv.yaml"
    if not p.exists():
        return
    try:
        import yaml
        with open(p, encoding="utf-8") as f:
            d = yaml.safe_load(f)
        MARKER_HSV_LOW = tuple(d["MARKER_HSV_LOW"])
        MARKER_HSV_HIGH = tuple(d["MARKER_HSV_HIGH"])
    except Exception:
        pass


_load_marker_hsv()

# ---- 精抓：末端系固定抓取偏移 ----
# 目标末端位置 = 杯心_base + GRASP_R_EE × GRASP_OFFSET_EE
# GRASP_OFFSET_EE: 抓取时末端相对杯心的偏移（末端坐标系：X=前,Y=左,Z=上）
# GRASP_R_EE:       标定时末端的朝向（3×3旋转矩阵），保证偏移与朝向自洽
# 用 calibrate_grasp_offset_base 自动标定，存 grasp_offset_base.yaml。
GRASP_OFFSET_EE = (0.0, 0.0, 0.0)
GRASP_R_EE = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
GRASP_OFFSET_BASE_PATH = str(CONFIG_DIR / "grasp_offset_base.yaml")


def _load_grasp_offset_base():
    """启动时从 yaml 加载末端系偏移和朝向（若存在）。"""
    global GRASP_OFFSET_EE, GRASP_R_EE
    p = CONFIG_DIR / "grasp_offset_base.yaml"
    if not p.exists():
        return
    try:
        import yaml
        with open(p, encoding="utf-8") as f:
            d = yaml.safe_load(f)
        GRASP_OFFSET_EE = tuple(d["GRASP_OFFSET_EE"])
        GRASP_R_EE = d["GRASP_R_EE"]
    except Exception:
        pass


_load_grasp_offset_base()

# ---- 全局 MCP 实例 ----
# 各 tools/*.py 导入此实例并用 @mcp.tool() 注册工具函数
mcp = FastMCP(
    name="SO101 Robot Arm Controller",
    instructions=(
        "Controls a 6-DOF SO101 robotic arm with STS3215 servos via LeRobot API. "
        "Joint angles in degrees. Gripper: 0=closed, 100=open."
    ),
    host=MCP_HOST,
    port=MCP_PORT,
)
