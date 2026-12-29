# Robot Sim Lab (`robot-sim-lab`)

基于 **MuJoCo + Python** 的开源机器人物理仿真实验室，面向机械臂运动学与动力学控制、真实工业协作机械臂建模（JAKA Zu 5）、视觉抓取（Grasping）以及强化学习（RL）实验。

An open-source robotics simulation playground powered by **MuJoCo** and **Python**, featuring industrial collaborative robot arm models (**JAKA Zu 5**), 6-DOF pose inverse kinematics, grasping, and reinforcement learning.

![JAKA Zu 5 MuJoCo Simulation](docs/jaka_zu5_preview.png)

---

## 目录结构 | Project Structure

```text
robot-sim-lab/
├── models/
│   ├── jaka_zu5/                 # 节卡 JAKA Zu 5 真实 6 轴协作机械臂原生 MJCF 模型
│   │   ├── jaka_zu5.xml          # 独立机械臂模型（基座位于世界原点，含真实惯量与 STL 网格）
│   │   ├── scene.xml             # JAKA Zu 5 实验室桌面工作台 + 待抓取物块 + 多相机场景
│   │   └── meshes/               # 官方 link0.STL ~ Link6.STL 三维连杆网格
│   └── six_dof_arm.xml           # 轻量级几何原语 6-DOF 教学机械臂场景
├── src/
│   └── robot_sim_lab/
│       ├── controllers.py        # 3D 位置与 6-DOF 完整位姿（位置 + SO(3) 姿态）阻尼最小二乘 IK
│       ├── env.py                # 通用 6-DOF 机械臂 MuJoCo 物理仿真环境封装
│       └── jaka_zu5.py           # JAKA Zu 5 专用仿真环境 JakaZu5Env 与垂直向下法兰姿态工具
├── examples/
│   ├── jaka_zu5_pose_demo.py     # JAKA Zu 5 保持末端垂直向下的三维圆周轨迹与预抓取悬停示例
│   └── ik_trajectory_demo.py     # 基础多航点三维位置闭环逆运动学跟踪示例
├── tests/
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

### 4. 运行全部单元测试 | Run Tests

```bash
pytest -v
```

---

## 路线图 | Roadmap

- [x] **6-DOF 通用机械臂基础仿真环境**：MJCF 建模、重力补偿与阻尼最小二乘闭环 IK 控制
- [x] **接入真实 JAKA Zu 5 协作机械臂模型**：官方 URDF/STL 转原生 MJCF + 6-DOF 完整位姿（位置+姿态）闭环控制
- [ ] **二指平行夹爪集成与物块抓取（Pick & Place）**：在 JAKA Zu 5 末端法兰挂载夹爪（如 Robotiq 2F-85 / DH- Robotics）实现完整抓取闭环
- [ ] **腕部相机与深度视觉仿真**：基于 `wrist_cam` 的 RGB-D 相机标定与抓取位姿估计
- [ ] **接入 Unitree G1 人形机器人与 Gymnasium RL 环境**：支持全身姿态控制与强化学习策略训练

---

## 开源协议 | License

本项目代码采用 [MIT License](LICENSE) 开源许可证；`models/jaka_zu5/` 中的机械臂网格与连杆参数致谢说明见 [`models/jaka_zu5/README.md`](models/jaka_zu5/README.md)。
