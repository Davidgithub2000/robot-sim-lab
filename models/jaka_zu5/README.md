# JAKA Zu 5 MuJoCo Description (`models/jaka_zu5`)

本目录包含 **JAKA Zu 5（节卡 5 kg 负载 6 轴协作机械臂，工作半径 954 mm）** 的原生 MuJoCo MJCF 物理模型与桌面实验场景。

## 文件说明

- `jaka_zu5.xml`：独立的 JAKA Zu 5 机械臂 MJCF 模型（基座 `link0` 位于世界坐标原点 `(0, 0, 0)`，与真实 JAKA 控制器基坐标系一致；末端法兰中心定义有 `ee_site`，`+Z` 轴沿法兰外法向）。
- `scene.xml`：完整实验室仿真场景（通过 `<include file="jaka_zu5.xml"/>` 引入机械臂，包含基座立柱、桌面工作台、目标指示球 `target_marker`、待操作物块以及多视角相机）。
- `meshes/`：`link0.STL` ~ `Link6.STL` 官方连杆三维网格模型。

## 模型参数来源与致谢 (Attribution)

连杆运动学、惯量参数及三维 STL 网格源自节卡机器人官方开源 ROS 2 描述包：
- Upstream Repository: [`JAKARobotics/jaka_ros2`](https://github.com/JAKARobotics/jaka_ros2) (`src/jaka_description/urdf/jaka_zu5.urdf` & `meshes/jaka_zu5_meshes/`)
