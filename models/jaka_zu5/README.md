# JAKA Zu 5 机械臂与夹爪模型 (`models/jaka_zu5`)

本目录包含 JAKA Zu 5 裸臂、D435 二指平行夹爪和可旋转三指柔性夹爪三套原生 MuJoCo MJCF 模型。三套配置共用 `meshes/` 中的机械臂连杆网格。

| 配置 | 机械臂模型 | 桌面场景 | 逆运动学控制点 |
| --- | --- | --- | --- |
| 裸臂 | `jaka_zu5.xml` | `scene.xml` | `ee_site` 法兰中心 |
| 二指 | `jaka_zu5_d435_gripper.xml` | `scene_d435_grasp.xml` | `grasp_site` 两指间抓取中心 |
| 三指 | `jaka_zu5_soft_gripper.xml` | `scene_soft_grasp.xml` | `ee_site` 包络中心，姿态与夹爪自旋解耦 |

两套夹爪均用 `d435_cam` 采集 RGB-D。二指场景以 `ee_site` 为法兰参考，观测 `target_block`。三指场景以 `flange_site` 为法兰参考，观测 `target_fruit`，通过 `gripper_tcp_site` 读取随夹爪自旋的位姿。

三指模型的相机固定在 `Link6` 上。仿真光心在法兰坐标系中的位置为 `(0, -85, 33) mm`，抓取中心位于 `(0, 0, 95) mm`。相机不随夹爪自旋。支架和外壳只用于显示，未计入额外质量和碰撞。外参取自仿真模型，实体安装需要重新标定。

## 机械结构与物理特性

1. **JAKA Zu 5 六轴机械臂本体**
   - 基座 `link0` 位于世界坐标原点 `(0, 0, 0)`，与真实 JAKA 控制器基坐标系一致。
   - 保留真实连杆质量、转动惯量与关节力矩限幅（肩肘 `184.22 N·m`、腕部 `30.19 N·m`）。
2. **可旋转三指多段弹性软体夹爪（挂载于 `Link6` 末端法兰）**
   - **独立轴向旋转关节（`gripper_rot_joint` / `act_gripper_rot`）**：支持绕夹爪中心轴 `±360°`（`[-2π, 2π]` rad）独立伺服旋转，抓取包络中心 `ee_site` 与夹爪自旋解耦，可在空间定点悬停时完成拧转采摘、旋拧或姿态定向。
   - **120° 均布三指欠驱动软指（3 指 × 3 段共 9 个弹性顺应指节）**：每根手指由近端（`prox`）、中段（`mid`）、远端软指尖（`dist`）三段串联组成，配置被动复位扭簧、阻尼及椭圆摩擦锥软硅胶接触垫（`condim="4"`，支持切向与扭转摩擦）。
   - **差动肌腱同步闭合（`soft_grasp_tendon` / `act_gripper_close`）**：单驱动器通过差动肌腱牵引全部 9 个柔性指节，接触球形果蔬或不规则物体时自动在各指节间分配形变实现柔顺包络抓取。

## 模型参数来源与致谢 (Attribution)

机械臂本体连杆运动学、惯量参数及三维 STL 网格源自节卡机器人官方开源 ROS 2 描述包：
- Upstream Repository: [`JAKARobotics/jaka_ros2`](https://github.com/JAKARobotics/jaka_ros2) (`src/jaka_description/urdf/jaka_zu5.urdf` & `meshes/jaka_zu5_meshes/`)
