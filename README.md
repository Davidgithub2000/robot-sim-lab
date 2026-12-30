# Robot Sim Lab (`robot-sim-lab`)

基于 **MuJoCo + Python** 的开源机器人物理仿真实验室，专注于 **节卡 JAKA Zu 5 六轴协作机械臂** 与 **可旋转三指多段弹性软体夹爪（Rotatable 3-Finger Compliant Soft Gripper）** 的柔顺包络抓取、轴向旋转/拧转操作、腕部视觉伺服及强化学习研究。

An open-source **MuJoCo + Python** robotics simulation lab focused on the **JAKA Zu 5** 6-DOF collaborative robot arm equipped with a **rotatable 120° 3-finger tendon-driven compliant soft gripper** for delicate enveloping grasping, axial twisting/orientation, wrist-camera perception, and Sim-to-Real control.

![JAKA Zu 5 + Rotatable 3-Finger Soft Gripper Scene](docs/jaka_zu5_preview.png)

---

## 核心特性 | Highlights

- **JAKA Zu 5 原生 MJCF 动力学模型**：基于官方 URDF 与三维连杆网格构建，基座与真实 JAKA 控制器坐标系原点严格对齐，保留真实转动惯量与关节力矩限幅。
- **可旋转三指多段弹性软体夹爪**：
  - **独立轴向旋转驱动（`±360°`）**：夹爪掌部配备独立旋转伺服关节（`gripper_rot_joint`），与机械臂 6-DOF 抓取中心 TCP 解耦，可在抓稳目标后执行原位轴向旋转/拧转采摘或姿态定向。
  - **3 指 × 3 段欠驱动弹性包络**：120° 均布三根软指（共 9 个带被动扭簧与阻尼的柔性指节 + 软硅胶高摩擦接触垫），由单根差动肌腱（`soft_grasp_tendon`）同步牵引，自适应贴合球形果蔬及不规则工件。
- **6-DOF 完整位姿逆运动学（Pose IK）**：基于 $SO(3)$ 对数映射的阻尼最小二乘控制器，同步闭环三维位置与末端轴向姿态。

---

## 目录结构 | Project Structure

```text
robot-sim-lab/
├── models/
│   ├── jaka_zu5/                     # JAKA Zu 5 + 可旋转三指柔性夹爪原生 MJCF 模型
│   │   ├── jaka_zu5.xml              # 机械臂 + 可旋转三指软体夹爪一体化模型
│   │   ├── scene.xml                 # 桌面抓取实验场景（球形果蔬目标、工件、放置盘与多视角相机）
│   │   └── meshes/                   # 官方 link0.STL ~ Link6.STL 连杆网格
│   └── six_dof_arm.xml               # 轻量级几何原语 6-DOF 教学机械臂场景
├── src/
│   └── robot_sim_lab/
│       ├── controllers.py            # 3D 位置与 6-DOF 位姿（位置 + SO(3) 姿态）阻尼最小二乘 IK
│       ├── env.py                    # 通用 6-DOF 机械臂 MuJoCo 物理仿真环境基类
│       └── jaka_zu5.py               # JakaZu5Env（集成柔性夹爪开合度、独立旋转角与指节形变观测）
├── examples/
│   ├── jaka_zu5_soft_grasp_demo.py   # 三指柔性包络抓取 → 提离 → 120° 轴向拧转 → 定点放置完整闭环示例
│   ├── jaka_zu5_pose_demo.py         # JAKA Zu 5 保持末端垂直向下的三维连续圆周轨迹跟踪示例
│   └── ik_trajectory_demo.py         # 基础多航点三维位置逆运动学跟踪示例
├── tests/
│   ├── test_jaka_zu5.py              # JAKA Zu 5 位姿 IK、夹爪独立旋转对称性及物理抓取拧转测试
│   └── test_arm_sim.py               # 基础仿真环境单元测试
├── pyproject.toml
└── LICENSE                           # MIT License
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

### 2. 运行三指柔性包络抓取 + 120° 轴向拧转 + 放置闭环示例 | Soft Grasp & Twist Demo

```bash
python3 examples/jaka_zu5_soft_grasp_demo.py \
  --save-gallery outputs/soft_gallery \
  --save-plot outputs/soft_grasp_telemetry.png
```

该示例完整演示：
1. **张开接近与垂直下探**：三指在被动扭簧作用下微张下探，无碰撞包围桌面球形目标（`R = 28 mm`）；
2. **差动肌腱自适应包络**：9 个柔性指节沿球面自适应弯曲贴合，包络下半球形成柔顺力封闭/形封闭；
3. **提离与 `+120°` 原位轴向拧转**：提离桌面至 `220 mm` 高度后，独立旋转关节驱动夹爪与目标同步旋转 `120°`（零打滑）；
4. **跨桌面定点轻放**：平稳转移至目标托盘中心（实测放置中心偏差 `< 1 mm`），释放肌腱张力柔顺张开撤离。

### 3. 运行 JAKA Zu 5 空间圆周轨迹跟踪示例 | Circular Pose Tracking Demo

```bash
python3 examples/jaka_zu5_pose_demo.py --save-plot outputs/jaka_zu5_tracking.png
```

### 4. 运行全部单元测试 | Run Tests

```bash
pytest -v
```

---

## 路线图 | Roadmap（聚焦 JAKA Zu 5 + 柔性抓取操作）

- [x] **6-DOF 机械臂基础物理仿真与阻尼最小二乘 IK 控制**
- [x] **接入真实 JAKA Zu 5 协作机械臂模型与 6-DOF 完整位姿闭环控制**
- [x] **可旋转三指多段弹性软体夹爪集成**：`±360°` 独立旋转自由度、差动肌腱欠驱动包络抓取、轴向拧转与定点放置闭环
- [ ] **腕部相机（`wrist_cam`）RGB-D 视觉仿真**：手眼标定（Eye-in-Hand）与球形果蔬/异形目标 6D 抓取位姿估计闭环
- [ ] **接触力与肌腱张力柔顺力控**：指腹法向接触力监测与防损伤自适应夹持力限幅控制
- [ ] **JAKA Zu 5 柔性操作 Gymnasium 强化学习环境与真实机械臂 SDK 对接**

---

## 开源协议 | License

本项目代码采用 [MIT License](LICENSE) 开源许可证；`models/jaka_zu5/` 中的机械臂网格与连杆参数致谢说明见 [`models/jaka_zu5/README.md`](models/jaka_zu5/README.md)。
