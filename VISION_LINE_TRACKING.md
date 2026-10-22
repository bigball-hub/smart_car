# 视觉巡线算法说明

本文档说明 `vision_line_track.py` 当前实现的视觉处理、轨迹误差、PID 转向及角速度换算。它依据当前源码整理。

## 1. 输入图像与 ROI

- 摄像头编号由 `CAMERA_ID` 配置，当前为 `1`。
- 当前默认摄像头输出左右拼接图：`STEREO_SIDE_BY_SIDE = True`。`get_left_image(frame)` 取图像左半边作为左目输入；若摄像头本身只输出左目图，应将该选项设为 `False`。
- 图像宽高由 `CAMERA_WIDTH`、`CAMERA_HEIGHT` 配置，当前为 `1280 x 480`。
- `detect_line(frame)` 只处理图像下方 ROI，起点比例为 `ROI_TOP_RATIO = 0.55`，也就是从图像高度 55% 处看到底部。

## 2. 图像处理与轨迹提取

`detect_line(frame)` 按以下步骤处理：

1. 将 ROI 从 BGR 转为灰度图。
2. 使用 `5 x 5` 高斯滤波平滑图像。
3. 使用 Otsu 自动阈值和反向二值化，让较暗的轨迹成为白色前景。
4. 使用 `5 x 5` 矩形核做一次开运算去除小噪点，再做两次闭运算填补轨迹小孔。
5. 提取外部轮廓，只保留面积最大的轮廓。
6. 若最大轮廓小于 ROI 面积的 `MIN_AREA_RATIO = 0.003`，认为没有可靠轨迹并返回 `None`。
7. 在选中的轮廓上取 `far`、`mid`、`near` 三条扫描带，位置分别为 ROI 高度的 `0.25`、`0.55`、`0.82`。扫描带中白色轨迹点超过 20 个时，以这些点 x 坐标的中位数作为该带的轨迹中心。
8. 至少有两个有效扫描中心才继续计算，否则认为未检测到轨迹。

三条扫描带的基础权重为：

| 扫描带 | 权重 |
|---|---:|
| far | 0.20 |
| mid | 0.30 |
| near | 0.50 |

因此距离小车较近的 `near` 中心对目标位置影响更大。缺少某一条扫描带时，会对存在的中心重新归一化权重。

## 3. 误差计算

`detect_line()` 计算加权轨迹中心 `target_x`，并与 ROI 的小车中心比较。相机安装偏移由 `CENTER_OFFSET_PX` 修正：

```text
car_center_x = ROI宽度 / 2 + CENTER_OFFSET_PX
target_x = 各有效扫描中心的加权平均
lateral_error = (target_x - car_center_x) / (ROI宽度 / 2)
```

若同时存在 `far` 和 `near` 两个中心，还会估计轨迹方向：

```text
heading_error = (far_x - near_x) / (ROI宽度 / 2)
```

综合误差为：

```text
error = clip(0.75 * lateral_error + 0.25 * heading_error, -1.2, 1.2)
```

误差是无单位的归一化量。`error > 0` 表示轨迹中心偏图像右侧，`error < 0` 表示偏左。检测成功时，函数返回：

```text
result, debug_image, binary_image
```

其中 `result` 是字典，包含 `error`、`lateral_error`、`heading_error`、`confidence`、`target_x` 和 `area`。检测失败时返回的 `result` 为 `None`。

## 4. 视觉 PID 输出 steer

视觉 PID 的参数在文件顶部配置：

```text
KP = 0.70
KI = 0.00
KD = 0.18
MAX_STEER = 100
STEER_SIGN = 1
```

每帧检测成功后，主程序将 `result["error"]` 和帧间隔 `dt` 传给 PID。计算过程为：

```text
P = error
I = clamp(I + error * dt, -1, 1)
D_raw = (error - previous_error) / dt
D = 0.7 * previous_D + 0.3 * D_raw
pid_output = KP * P + KI * I + KD * D
steer = clip(pid_output * MAX_STEER, -MAX_STEER, MAX_STEER)
steer = steer * STEER_SIGN
```

第一帧的微分项设为 0。`steer` 是归一化 PID 输出放大后的控制量，范围 `-100` 到 `+100`，不是物理角速度。

视觉模块约定 `steer > 0` 表示向右转，`steer < 0` 表示向左转。若实际方向相反，可检查 `STEER_SIGN`。

## 5. steer 转换为 STM32 角速度 w

`steer_to_angular_velocity(steer, max_angular_radps)` 将视觉转向量换算为 STM32 使用的角速度：

```text
steer_ratio = clip(steer / MAX_STEER, -1, 1)
w = -steer_ratio * abs(max_angular_radps)
```

负号用于匹配 STM32 的角速度约定：正 `w` 表示左转，而视觉正 `steer` 表示右转。因此视觉 `steer` 为正时，转换结果 `w` 为负。`max_angular_radps` 决定角速度绝对值上限；当前函数默认值为 `0.4 rad/s`，混合控制器会将自己的 `MAX_ANGULAR_RADPS` 传入。

## 6. 视觉速度计算

`calculate_speed(error, confidence)` 根据偏差和置信度计算视觉模块自己的整数速度建议：

```text
abs_error = min(abs(error), 1)
reduction = 0.55 * abs_error
speed = BASE_SPEED * (1 - reduction)
若 confidence < 0.5：speed *= 0.7
speed = clip(speed, MIN_SPEED, MAX_SPEED)
```

当前默认 `BASE_SPEED = 40`、`MIN_SPEED = 20`、`MAX_SPEED = 50`。这是模块内部的整数速度量，不应直接当作 `m/s`。当前 `controller.py` 使用固定的 `FORWARD_SPEED_MPS`，没有使用这个视觉速度建议。

## 7. 置信度与丢线

置信度由轮廓面积和有效扫描中心数量组成：

```text
area_confidence = min(1, area / (ROI面积 * 0.10))
point_confidence = 有效扫描中心数 / 3
confidence = 0.5 * area_confidence + 0.5 * point_confidence
```

没有轮廓、轮廓面积过小或有效扫描中心少于两个时，`detect_line()` 返回 `result = None`。视觉主程序会把显示用的 `speed` 和 `steer` 置零并重置 PID；视觉文件本身不通过串口发送控制命令。

## 8. 与混合控制器的关系

当前 `controller.py` 调用 `get_left_image()` 和 `detect_line()` 获取视觉结果。红外有有效黑线读数时优先使用红外 PID；红外本轮无有效结果时才使用视觉误差和视觉 PID。控制器将视觉 `steer` 转换为 `w`，并通过 `sender.py` 发送。当前混合控制器的前进速度仍由 `FORWARD_SPEED_MPS` 固定设置，不采用 `calculate_speed()` 的整数结果。