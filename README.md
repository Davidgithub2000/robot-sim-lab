# Robot Sim Lab (`robot-sim-lab`)

基于 **MuJoCo + Python** 的开源机器人物理仿真实验室，面向机械臂运动学与动力学控制、视觉抓取（Grasping）、人形机器人控制以及强化学习（RL）实验。

An open-source robotics simulation playground powered by **MuJoCo** and **Python**, focusing on collaborative robot arm kinematics/control, grasping, humanoid locomotion/manipulation, and reinforcement learning.

---

## 目录结构 | Project Structure

```text
robot-sim-lab/
├── models/
│   └── six_dof_arm.xml           # 6-DOF 桌面协作机械臂 + 实验台 + 抓取物块 MJCF 场景
├── src/
│   └── robot_sim_lab/
│       ├── __init__.py
│       ├── controllers.py        # 阻尼最小二乘（Damped Least Squares）雅可比逆运动学控制器
│       └── env.py                # MuJoCo 6-DOF 机械臂仿真环境封装（支持重力补偿与离屏渲染）
├── examples/
│   └── ik_trajectory_demo.py     # 多航点三维空间闭环逆运动学轨迹跟踪示例
├── tests/
│   └── test_arm_sim.py           # 模型加载与闭环 IK 收敛精度单元测试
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

### 2. 运行闭环逆运动学（IK）轨迹跟踪示例 | Run IK Demo

```bash
python3 examples/ik_trajectory_demo.py --save-plot outputs/ik_tracking.png
```

该示例会加载 6 自由度桌面机械臂模型（`models/six_dof_arm.xml`），在三维工作空间内依次跟踪 4 个目标航点，输出每个航点的末端定位误差（毫米级），并可选保存 XYZ 三轴轨迹跟踪曲线图。

### 3. 运行单元测试 | Run Tests

```bash
pytest -v
```

---

## 路线图 | Roadmap

- [x] **6-DOF 桌面机械臂基础仿真环境**：MJCF 建模、重力补偿与阻尼最小二乘闭环 IK 控制
- [ ] **夹爪抓取与接触动力学仿真**：平行二指夹爪开合控制与物块抓取任务（Pick & Place）
- [ ] **腕部相机与深度视觉仿真**：基于 `wrist_cam` 的 RGB-D 相机标定与抓取位姿估计闭环
- [ ] **Gymnasium 强化学习环境封装**：标准化 `reset/step` 接口，支持 PPO / SAC 策略训练
- [ ] **真实机械臂模型扩展**：对接 JAKA 协作机械臂与 Unitree 人形机器人 URDF/MJCF 模型

---

## 开源协议 | License

本项目采用 [MIT License](LICENSE) 开源许可证。
