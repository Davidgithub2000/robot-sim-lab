# Robot Sim Lab (`robot-sim-lab`)

基于 **MuJoCo + Python** 的机械臂仿真实验室。JAKA Zu 5 支持裸臂位姿控制，以及腕部 D435 引导的二指物块抓放和三指果实抓取、旋转与放置。

Simulate a JAKA Zu 5 arm with 6-DOF pose IK and D435-guided grasping with either a parallel or rotary three-finger soft gripper.

![JAKA Zu 5 MuJoCo Simulation](docs/jaka_zu5_preview.png)

---

## 目录结构 | Project Structure

```text
robot-sim-lab/
├── models/
│   ├── jaka_zu5/                 # 节卡 JAKA Zu 5 真实 6 轴协作机械臂原生 MJCF 模型
│   │   ├── includes/             # 单一真值共享机械臂默认类、网格材质与 6 轴伺服定义
│   │   ├── tools/                # 独立可插拔末端工具模块（供 MjSpec 动态挂载）
│   │   ├── jaka_zu5.xml          # 独立机械臂本体模型（基座位于世界原点，统一暴露 flange_site）
│   │   ├── jaka_zu5_d435_gripper.xml # JAKA Zu 5 + Eye-in-Hand RealSense D435 + 平行二指夹爪
│   │   ├── jaka_zu5_soft_gripper.xml # JAKA Zu 5 + D435 + 可旋转三指柔性夹爪
│   │   ├── scene.xml             # JAKA Zu 5 实验室桌面工作台 + 待抓取物块 + 多相机场景
│   │   ├── scene_d435_grasp.xml  # D435 视觉引导桌面抓取与放置场景
│   │   ├── scene_soft_grasp.xml  # 三指抓取、旋转和放置球形果实
│   │   └── meshes/               # 官方 link0.STL ~ Link6.STL 三维连杆网格
│   └── six_dof_arm.xml           # 轻量级几何原语 6-DOF 教学机械臂场景
├── src/
│   └── robot_sim_lab/
│       ├── camera.py             # 统一 RGBDCamera 接口、SimRealSenseD435 与真机 HardwareRealSenseD435
│       ├── composer.py           # 基于 MuJoCo 4.x MjSpec 的机械臂 + 末端 + 障碍物工位动态拼装器
│       ├── controllers.py        # 阻尼最小二乘 IK 与带限位/虚拟底面/三维避碰约束的 QP-IK 求解器
│       ├── env.py                # 通用 6-DOF 机械臂 MuJoCo 物理仿真环境封装（原生支持 MjSpec）
│       ├── hardware.py           # 统一 JakaRobotDriver 硬件抽象层（SimJakaDriver ↔ 真机 jkrc SDK）
│       ├── jaka_zu5.py           # JAKA Zu 5 专用仿真环境 JakaZu5Env 与垂直向下法兰姿态工具
│       ├── jaka_zu5_d435.py      # 两种夹爪共用的腕部相机、手眼变换和定位控制
│       ├── jaka_zu5_grasp.py     # JAKA Zu 5 视觉抓取环境 JakaZu5GraspEnv（D435 + 二指夹爪）
│       ├── jaka_zu5_soft_grasp.py # 三指柔性夹爪环境 JakaZu5SoftGraspEnv
│       └── vision.py             # RGB-D 分割、反投影、球面拟合与物块位姿估计
├── examples/
│   ├── industrial_hal_qp_demo.py # MjSpec 动态工位 + QP-IK 柱状障碍物实时避碰 + Sim-to-Real HAL 示例
│   ├── grasp_demo.py             # 选择二指（two）或三指（three）
│   ├── jaka_zu5_soft_grasp_demo.py # 三指抓取与轴向旋转示例
│   ├── d435_vision_grasp_demo.py # Eye-in-Hand RealSense D435 视觉引导 Pick & Place 示例
│   ├── jaka_zu5_pose_demo.py     # JAKA Zu 5 保持末端垂直向下的三维圆周轨迹与预抓取悬停示例
│   └── ik_trajectory_demo.py     # 基础多航点三维位置闭环逆运动学跟踪示例
├── tests/
│   ├── test_industrial_hal_qp.py # MjSpec 零警告拼装、QP-IK 安全底面/避碰与真机 SDK 协议单元测试
│   ├── test_soft_d435.py         # 三指手眼变换、果心定位、异常深度和端到端抓放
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
| `three` 三指柔性夹爪 | `JakaZu5SoftGraspEnv` | 腕部 D435 模拟 RGB-D 点云拟合果心与半径 | `close=1` 闭合，`0` 张开，`rot_rad` 控制自旋角度 |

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

### 5. D435 三指柔性夹爪视觉抓取 | Vision-Guided Soft Gripper

![三指柔性夹爪仿真](docs/jaka_zu5_soft_preview.png)

```bash
# 实时查看单次抓取
python examples/grasp_demo.py three --viewer
# 指定果实初始位置（米），保存视觉定位图、四张抓取截图和运动曲线
python examples/grasp_demo.py three --fruit-x 0.51 --fruit-y -0.19 --save-gallery outputs/soft_grasp --save-plot outputs/soft_grasp_tracking.png
# 在 x = 0.48–0.62 m、y = -0.22 至 -0.10 m 的桌面区域内随机放置果实
python examples/grasp_demo.py three --randomize --episodes 50 --seed 42 --depth-noise 0.002
```

机械臂先到固定观察位，采集一帧对齐的 RGB-D 图像。程序分割红色区域，将有效深度反投影到相机坐标系，再通过法兰正运动学和手眼外参转换到世界坐标系。`detect_fruit_center` 对可见果面拟合球心和半径，剔除离群点后再拟合一次。示例将控制点设在估计果心上方 8 mm，随后闭合、提升、旋转 120°、放置并松开。初始位置参数只用于布置场景，仿真真值用于评估和绘图。

当前示例面向水平桌面上的单个静止红色球形果实。有效深度不足、球面拟合不可靠或果心超出抓取区时，机械臂停在观察位并报告失败。深度噪声标准差为 `depth_noise × depth²`，深度单位为米。多轮运行只保存第一轮图片，任一轮失败时脚本返回非零退出码。

示例以仿真果心高度和姿态评估抓取。提升后与旋转后的高度均需超过 180 mm，旋转角与目标相差小于 10°，松开后水平落点偏差小于 25 mm，且果心高度与估计半径相差小于 5 mm。

### 6. 工业级 `MjSpec` 动态拼装、QP-IK 避碰与真机 JAKA SDK 硬件抽象层 | Industrial HAL & QP-IK

```bash
# 仿真运行：动态挂载 D435+三指软爪+桌面障碍立柱，经 HAL 执行 QP-IK 实时绕障抓扭与放置
python3 examples/industrial_hal_qp_demo.py --save-summary outputs/industrial_qp_hal.png

# 真机切换：仅通过参数切换至节卡官方 jkrc SDK + 实体 RealSense D435（高层任务代码零修改）
python3 examples/industrial_hal_qp_demo.py --real --jaka-ip 192.168.1.100
```

- **消除重复资产与 `MjSpec` 动态组合（`composer.py`）**：抽离 `models/jaka_zu5/includes/` 公共机械臂参数，支持通过 `compose_jaka_zu5_spec(tool="none"|"parallel"|"soft", obstacles=[...])` 在内存中动态把独立夹爪模块挂载至裸臂 `flange_site` 并注入工位障碍物。
- **带安全不等式约束的二次规划微分逆运动学（`constrained_qp_pose_ik`）**：无需安装外部重型求解器，纯 NumPy 对偶投影求解器实时强制执行**关节限位缓冲**、**桌面虚拟安全底面（`min_tcp_z`）**以及基于 `mj_geomDistance` 的**三维几何体避碰速度阻尼器（CBF Velocity Damper）**。
- **仿真/真机统一硬件抽象接口（`hardware.py`）**：上层控制逻辑统一面向 `JakaRobotDriver` 编程，无缝切换 `SimJakaDriver` 与 `HardwareJakaSdkDriver`（内置米/旋转矩阵 ↔ 节卡控制器毫米/外旋 XYZ RPY 双向转换、上下电使能生命周期管理及 `servo_j` 单步安全限幅）。

### 7. 运行全部单元测试 | Run Tests

```bash
pytest -v
```

---

## 路线图 | Roadmap（聚焦 JAKA Zu 5 工业与柔顺操作落地）

- [x] **6-DOF 通用机械臂基础仿真环境**：MJCF 建模、重力补偿与阻尼最小二乘闭环 IK 控制
- [x] **接入真实 JAKA Zu 5 协作机械臂模型**：官方 URDF/STL 转原生 MJCF + 6-DOF 完整位姿（位置+姿态）闭环控制
- [x] **二指平行夹爪与可旋转三指多段弹性软体夹爪双末端并存**：支持 `grasp_demo.py two/three` 一键切换
- [x] **腕部相机与深度视觉仿真（Eye-in-Hand RealSense D435）**：统一 `RGBDCamera` 接口，支持 PCA 4-DOF 抓取与两轮球面拟合果心定位
- [x] **工业级模块化拼装、约束 QP-IK 与真机 JAKA SDK 硬件抽象层**：`MjSpec` 动态工位组合、`mj_geomDistance` 三维实时避碰及 `SimJakaDriver ↔ HardwareJakaSdkDriver (jkrc)` 统一接口
- [ ] **真机手眼标定工具链与三指接触力/防损伤恒力夹持闭环**

---

## 开源协议 | License

本项目代码采用 [MIT License](LICENSE) 开源许可证；`models/jaka_zu5/` 中的机械臂网格与连杆参数致谢说明见 [`models/jaka_zu5/README.md`](models/jaka_zu5/README.md)。
