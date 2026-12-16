# 视觉巡线算法说明

本文档说明 `vision_line_track.py` 当前实现的视觉处理、轨迹误差、PID 转向及角速度换算。它依据当前源码整理。

## 1. 输入图像与 ROI

- 摄像头编号由 `CAMERA_ID` 配置，当前为 `1`。
- 当前默认摄像头输出左右拼接图：`STEREO_SIDE_BY_SIDE = True`。`get_left_image(frame)` 取图像左半边作为左目输入，`get_right_image(frame)` 取图像右半边作为右目输入；若摄像头本身只输出单目图，应将该选项设为 `False`（此时右目不可用）。
- `detect_best_line(frame)` 实现**左目优先、右目兜底**：先用左目检测，左目丢线（`result is None`）时自动改用右目检测。返回 `result, debug, binary, eye, diag`，其中 `eye` 为 `"left"`、`"right"` 或 `None`，`diag` 记录两目各自的检测结果。右目结果通过 `RIGHT_ERROR_SIGN`（默认 `1`）修正误差方向。

## 1.1 丢线搜索（仅视觉，加权投票决定方向，丢线不停车）

当左右双目**都丢线**时，`InertiaGate` 让小车**不因丢线而停车**，而是采用"转圈搜索"：
保持上一次前进线速度，以接近最大转向角转圈，直到重新检测到轨迹为止。
**转圈方向由丢线前若干控制帧的转向符号做加权求和决定**（越近的帧权重越大；加权和为 0 时用默认方向）。

配置（`vision_line_track.py` 顶部）：

| 参数 | 默认 | 含义 |
|---|---|---|
| `INERTIA_ENABLE` | `True` | 是否启用丢线搜索；为 `True` 时丢线不停车，转圈找线 |
| `INERTIA_DIR_VOTE_FRAMES` | `5` | 参与加权投票的最近控制帧数量 |
| `INERTIA_MIN_STEER` | `5` | `\|steer\|` 小于该值的帧视为弃权票 |
| `INERTIA_SEARCH_DIR` | `1` | 加权求和为 0（平票/全弃权）时的默认方向（`+1` 右 / `-1` 左） |
| `INERTIA_SEARCH_SPEED_MPS` | `0.05` | 从未记录到线速度时使用的最小搜索速度（m/s） |

用法：

```python
gate = InertiaGate()                       # 控制器初始化一次
# 检测到线时（PID 已算出 steer）：
gate.update(steer, linear_x_mps)           # 记录前进速度，并把本帧转向符号入投票队列
# 双目全丢线时：
gate.tick_lost()                           # 仅累计帧数
steer = gate.inertia_steer()               # 投票方向对应的接近最大转向角 ±0.98*MAX_STEER
linear_x_mps = gate.inertia_speed()        # 沿用上次前进速度（无记录时用搜索速度）
```

方向加权投票规则：
- 每帧 `steer >= INERTIA_MIN_STEER` 记 `+1`（右），`steer <= -INERTIA_MIN_STEER` 记 `-1`（左），否则记 `0`（弃权）。
- 只保留最近 `INERTIA_DIR_VOTE_FRAMES` 帧；窗口内第 `i` 帧（越靠后越新）权重为 `i+1`，**越近权重越大**。
- 加权和 `Σ(符号 × 权重)`：`>0` → 向右，`<0` → 向左，`==0`（平票/全弃权）→ `INERTIA_SEARCH_DIR`。
- 举例（5 帧）：`[右,右,右,左,左]` 权重 1~5 → `1+2+3-4-5=-3 <0`，判为向左（最近两帧为左）。
- `inertia_steer()` 输出 `±0.98*MAX_STEER`，略低于满量程，避免换算时 `angle_deg` 正好落在 60° 硬边界（`>=60` 会抛 `ValueError` 导致停车）。

说明：

- 丢线搜索只在**视觉双目全丢**时触发；混合控制器 `controller.py` 中仅当红外无效、且视觉双目全丢时才启用视觉搜索，红外接管时会 `vision_gate.reset()`。
- **丢线不再因丢线停车**：仅当把 `INERTIA_ENABLE` 设为 `False` 时，丢线才会回到"停车"逻辑。
- `inertia_steer()` 仍是视觉归一化转向量，需经 `steer_to_angular_velocity()` 换算为 `w` 后再发送。
- 图像宽高由 `CAMERA_WIDTH`、`CAMERA_HEIGHT` 配置，当前为 `1280 x 480`。
- `detect_line(frame)` 只处理图像下方 ROI，起点比例为 `ROI_TOP_RATIO = 0.55`，也就是从图像高度 55% 处看到底部。

## 2. 图像处理与轨迹提取

`detect_line(frame)` 按以下步骤处理：

1. 将 ROI 从 BGR 转为灰度图。
2. 使用 `5 x 5` 高斯滤波平滑图像。
3. 使用 Otsu 自动阈值和反向二值化，让较暗的轨迹成为白色前景。
4. 使用 `5 x 5` 矩形核做一次开运算去除小噪点，再做两次闭运算填补轨迹小孔。
5. 提取外部轮廓，只保留面积最大的轮廓。
6. 若最大轮廓小于 ROI 面积的 `MIN_AREA_RATIO = 0.003`，认为没有可靠轨迹并返回 `None`；若最大轮廓大于 ROI 面积的 `MAX_AREA_RATIO = 0.5`，视为视觉数据无效（大片黑色、阴影或镜头遮挡），同样返回 `None`。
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

当前 `controller.py` 与 `pure_vision_controller.py` 均调用 `detect_best_line()` 获取视觉结果：先取左目检测，左目丢线时自动切换到右目。红外有有效黑线读数时优先使用红外 PID；红外本轮无有效结果时才使用视觉误差和视觉 PID。控制器将视觉 `steer` 转换为 `w`，并通过 `sender.py` 发送。当前混合控制器的前进速度仍由 `FORWARD_SPEED_MPS` 固定设置，不采用 `calculate_speed()` 的整数结果。

> 说明：右目是左目的镜像视角依据相机输出方式而定。若右目画面被水平镜像，偏差方向会相反，此时应将 `vision_line_track.py` 中的 `RIGHT_ERROR_SIGN` 设为 `-1`。首次启用右目兜底时，请架空驱动轮观察单目切换时的转向方向是否正确。