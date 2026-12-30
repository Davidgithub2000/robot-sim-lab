# Robot Sim Lab (`robot-sim-lab`)

基于 **MuJoCo + Python** 的机械臂仿真实验室。JAKA Zu 5 支持裸臂位姿控制、D435 引导的二指物块抓放，以及三指柔性夹爪的果实包络抓取与旋转。

Simulate a JAKA Zu 5 arm with 6-DOF pose IK, a D435-guided parallel gripper, or a rotary three-finger soft gripper.

![JAKA Zu 5 MuJoCo Simulation](docs/jaka_zu5_preview.png)

---

## 目录结构 | Project Structure

```text
robot-sim-lab/
├── models/
│   ├── jaka_zu5/                 # 节卡 JAKA Zu 5 真实 6 轴协作机械臂原生 MJCF 模型
│   │   ├── jaka_zu5.xml          # 独立机械臂模型（基座位于世界原点，含真实惯量与 STL 网格）
│   │   ├── jaka_zu5_d435_gripper.xml # JAKA Zu 5 + Eye-in-Hand RealSense D435 + 平行二指夹爪
│   │   ├── jaka_zu5_soft_gripper.xml # JAKA Zu 5 + 可旋转三指柔性夹爪
│   │   ├── scene.xml             # JAKA Zu 5 实验室桌面工作台 + 待抓取物块 + 多相机场景
│   │   ├── scene_d435_grasp.xml  # D435 视觉引导桌面抓取与放置场景
│   │   ├── scene_soft_grasp.xml  # 三指抓取、旋转和放置球形果实
│   │   └── meshes/               # 官方 link0.STL ~ Link6.STL 三维连杆网格
│   └── six_dof_arm.xml           # 轻量级几何原语 6-DOF 教学机械臂场景
├── src/
│   └── robot_sim_lab/
│       ├── camera.py             # 统一 RGBDCamera 接口、SimRealSenseD435 与真机 HardwareRealSenseD435
│       ├── controllers.py        # 3D 位置与 6-DOF 完整位姿（位置 + SO(3) 姿态）阻尼最小二乘 IK
│       ├── env.py                # 通用 6-DOF 机械臂 MuJoCo 物理仿真环境封装
│       ├── jaka_zu5.py           # JAKA Zu 5 专用仿真环境 JakaZu5Env 与垂直向下法兰姿态工具
│       ├── jaka_zu5_grasp.py     # JAKA Zu 5 视觉抓取环境 JakaZu5GraspEnv（D435 + 二指夹爪）
│       ├── jaka_zu5_soft_grasp.py # 三指柔性夹爪环境 JakaZu5SoftGraspEnv
│       └── vision.py             # RGB-D 分割、反投影与 2D PCA / OBB 4-DOF 抓取位姿估计
├── examples/
│   ├── grasp_demo.py             # 选择二指（two）或三指（three）
│   ├── jaka_zu5_soft_grasp_demo.py # 三指抓取与轴向旋转示例
│   ├── d435_vision_grasp_demo.py # Eye-in-Hand RealSense D435 视觉引导 Pick & Place 示例
│   ├── jaka_zu5_pose_demo.py     # JAKA Zu 5 保持末端垂直向下的三维圆周轨迹与预抓取悬停示例
│   └── ik_trajectory_demo.py     # 基础多航点三维位置闭环逆运动学跟踪示例
├── tests/
│   ├── test_jaka_zu5_soft_grasp.py # 三指抓取、旋转及两种夹爪的控制隔离测试
│   ├── test_d435_vision_grasp.py # D435 相机、手眼坐标变换、4-DOF 视觉估计与闭环抓取测试
│   ├── test_jaka_zu5.py          # JAKA Zu 5 模型编译、零自碰撞与 6-DOF 位姿 IK 精度测试
│   └── test_arm_sim.py           # 通用仿真环境单元测试
├── pyproject.toml
└── LICENSE                       # MIT License
```

---

## 快速开始 | Quick Start

### 1. 安装依赖 | Installation

推荐使用 Python 3.10+ 虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,viz]"
```

Windows PowerShell 下可直接使用项目虚拟环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,viz]"
```

### 选择夹爪 | Select a gripper

在项目根目录运行以下命令。使用 Windows 虚拟环境时，可将 `python` 替换为 `.\.venv\Scripts\python.exe`。

```bash
python examples/grasp_demo.py two --randomize --episodes 5
python examples/grasp_demo.py three --save-gallery outputs/soft_grasp
```

| 模式 | Python 环境 | 目标定位 | 控制参数 |
| --- | --- | --- | --- |
| `two` 二指平行夹爪 | `JakaZu5GraspEnv` | 腕部 D435 模拟 RGB-D 图像估计物块位置与偏航角 | `opening=1` 全开，`0` 闭合 |
| `three` 三指柔性夹爪 | `JakaZu5SoftGraspEnv` | 从仿真场景读取球形果实初始位置 | `close=1` 闭合，`0` 张开，`rot_rad` 控制自旋角度 |

两种夹爪使用独立场景，无需切换 Git 分支或改写 XML。原有两个独立脚本仍可运行。裸臂环境继续使用 `JakaZu5Env`。

### 2. 运行 JAKA Zu 5 真实机械臂 6-DOF 位姿轨迹仿真 | JAKA Zu 5 Demo

```bash
python3 examples/jaka_zu5_pose_demo.py --save-plot outputs/jaka_zu5_tracking.png
```

该示例加载 **JAKA Zu 5** 原生 MJCF 场景（`models/jaka_zu5/scene.xml`），在保持末端法兰严格垂直向下（6-DOF 位置 + 姿态同步闭环）的约束下，完成工作台上方半径 120 mm 的三维连续圆周运动并精准悬停至待抓取物块正上方。

（在无显示器服务器上如需导出离屏 3D 渲染快照，可运行：`MUJOCO_GL=egl python3 examples/jaka_zu5_pose_demo.py --save-snapshot outputs/jaka_zu5_render.png`）

### 3. 运行轻量教学机械臂航点跟踪示例 | Basic Arm Demo

```bash
python3 examples/ik_trajectory_demo.py --save-plot outputs/ik_tracking.png
```

### 4. 运行 Eye-in-Hand RealSense D435 视觉引导抓取示例 | D435 Vision-Guided Grasp Demo

```bash
# 离线运行并保存 4 宫格分析图 + 双视角动态 GIF
python3 examples/d435_vision_grasp_demo.py --block-x 0.54 --block-y -0.13 --block-yaw-deg 32 --save-summary outputs/d435_grasp_summary.png --save-gif outputs/d435_grasp_demo.gif

# 弹出实时 3D 交互窗口动态播放完整抓取过程（支持鼠标拖拽与随机循环抓取）
python3 examples/d435_vision_grasp_demo.py --viewer --randomize --loop
```

该示例在 `JakaZu5GraspEnv` 中通过末端腕部安装的可复用 `SimRealSenseD435` 相机采集对齐 RGB-D 图像，结合机械臂正运动学与手眼外参 `T_flange_cam` 完成目标分割、深度反投影与 4-DOF 抓取位姿 `(x, y, z, yaw)` 估计，并驱动二指平行夹爪完成抓取与放置闭环。

#### 切换实体 RealSense D435 相机（Sim-to-Real）

仿真与真机共用 `RGBDCamera` 抽象接口与 `detect_target_grasp_pose` 感知流水线；接入实体 D435 时仅需安装 `pyrealsense2` 并将相机实例替换为 `HardwareRealSenseD435`：

```python
from robot_sim_lab import HardwareRealSenseD435, detect_target_grasp_pose

with HardwareRealSenseD435(width=640, height=480, fps=30) as cam:
    frame = cam.get_frame()
    candidate = detect_target_grasp_pose(frame, t_world_cam_calibrated)
```

### 5. 三指柔性夹爪抓取与旋转 | Soft Gripper Demo

![三指柔性夹爪仿真](docs/jaka_zu5_soft_preview.png)

```bash
python examples/jaka_zu5_soft_grasp_demo.py --save-gallery outputs/soft_grasp --save-plot outputs/soft_grasp_tracking.png
```

三指夹爪通过肌腱驱动九个指节包络球形果实，提升后绕夹爪轴旋转 120°，再移动至放置区松开。示例可导出四个阶段的截图和运动曲线。该场景尚未接入 D435 视觉定位。

### 6. 运行全部单元测试 | Run Tests

```bash
pytest -v
```

---

## 路线图 | Roadmap

- [x] **6-DOF 通用机械臂基础仿真环境**：MJCF 建模、重力补偿与阻尼最小二乘闭环 IK 控制
- [x] **接入真实 JAKA Zu 5 协作机械臂模型**：官方 URDF/STL 转原生 MJCF + 6-DOF 完整位姿（位置+姿态）闭环控制
- [x] **二指平行夹爪集成与物块抓取（Pick & Place）**：在 JAKA Zu 5 末端法兰挂载对称二指平行夹爪，实现桌面物块精准抓取与放置闭环
- [x] **三指柔性夹爪** 支持球形果实的包络抓取、提升、轴向旋转与放置
- [x] **腕部相机与深度视觉仿真（Eye-in-Hand RealSense D435）**：抽象统一 `RGBDCamera` 接口（`SimRealSenseD435` / `HardwareRealSenseD435`），实现手眼坐标变换、深度反投影与 4-DOF 视觉引导抓取
- [ ] **接入 Unitree G1 人形机器人与 Gymnasium RL 环境**：支持全身姿态控制与强化学习策略训练

---

## 开源协议 | License

本项目代码采用 [MIT License](LICENSE) 开源许可证；`models/jaka_zu5/` 中的机械臂网格与连杆参数致谢说明见 [`models/jaka_zu5/README.md`](models/jaka_zu5/README.md)。
