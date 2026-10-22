# 红外巡线输出、偏差与 PID 控制说明

本文档按当前 `IR_line_track.py`、`receiver.py`、`calculator.py`、`controller.py` 和 `sender.py` 的实现整理。

## 1. 红外模块输出

程序以 115200 波特率连接红外模块，并发送以下 ASCII 命令请求只输出数字量：

```text
$0,0,1#
```

每帧使用 `$` 作为帧头、`#` 作为帧尾，内容包含八个传感器编号和值，例如：

```text
$D,x1:0,x2:1,x3:1,x4:1,x5:1,x6:1,x7:1,x8:1#
```

`D` 表示数字量帧。程序按 `x1` 到 `x8` 的编号重排并验证数据；每个值只能是 `0` 或 `1`。项目约定 `0` 表示检测到黑线，`1` 表示白底。帧可以分多次到达，`receiver.IRFrameParser` 会缓存不完整内容，收到完整有效帧后，`read_ir_digital()` 返回 `[x1, x2, ..., x8]`。

退出时，红外模块收到停止输出命令：

```text
$0,0,0#
```

## 2. 偏差 e 的计算

八路探头相邻间距为 1 cm，以 x4 和 x5 的中点为阵列中心，探头坐标为：

| 探头 | x1 | x2 | x3 | x4 | x5 | x6 | x7 | x8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 位置（cm） | -3.5 | -2.5 | -1.5 | -0.5 | +0.5 | +1.5 | +2.5 | +3.5 |

对每个数字量为 `0` 的探头，取其位置并求平均：

```text
e = 黑线探头位置之和 / 检测到黑线的探头数量
```

其中 `B` 是检测到黑线的探头集合，`p_i` 是对应探头的位置。代码实现为 `IR_line_track.calculate_error(digital)`，返回单位为厘米的偏差。

示例：

- `[0,1,1,1,1,1,1,1]`：只有 x1 检测到黑线，`e = -3.5 cm`。
- `[1,1,1,0,0,1,1,1]`：x4、x5 检测到黑线，`e = 0 cm`。
- 全部为 `1`：没有探头检测到黑线，返回 `None`，表示丢线。

正偏差表示黑线位于探头阵列中心右侧；负偏差表示在左侧。

## 3. PID 与转向角速度

`calculator.PIDController.update_line_error(digital)` 调用 `calculate_error()`，将有效偏差保存为 `line_error_cm`。全白时该方法保留上次有效偏差；不过当前 `controller.py` 会在全白时直接停车，不会继续使用旧偏差行驶。

PID 使用归一化偏差：

```text
e_norm = e_cm / 3.5
```

探头覆盖范围内，`e_norm` 约为 `-1` 到 `+1`。PID 随后计算积分、微分和控制输出：

```text
I = clamp(I + e_norm * dt, -integral_limit, integral_limit)
D = (e_norm - previous_e_norm) / dt
u = clamp(KP * e_norm + KI * I + KD * D, output_min, output_max)
```

角速度计算为：

```text
w = clamp(-u * max_angular_radps, -max_angular_radps, max_angular_radps)
```

负号匹配项目的转向约定：偏差为正时黑线在右侧，需要右转；STM32 协议中正 `w` 表示左转，因此偏差为正应产生负 `w`。`dt` 未显式传入时，由单调时钟计算两次 PID 更新的间隔。
### 当前控制器参数

`controller.py` 当前配置为：

- 前进线速度 `FORWARD_SPEED_MPS = 0.2 m/s`，固定值。
- `KP = 0.5`、`KI = 0.0`、`KD = 0.5`。
- `MAX_ANGULAR_RADPS = 100.0 rad/s`，作为角速度限幅和缩放值传入 PID。
- `IR_TIMEOUT_S = 0.3 s`；红外数据超时会停车。
- `CONTROL_PERIOD_S = 0.05 s`，为循环等待目标周期；控制帧在收到有效红外帧时发送，因此实际发送频率还受红外模块输出频率与串口读取影响。

`MAX_ANGULAR_RADPS` 是当前代码配置，不是硬件推荐值。应依据底盘和 STM32 的速度范围设为合理上限。

## 4. 发给 STM32 的控制帧

`sender.send_command()` 将线速度 `v` 和角速度 `w` 打包为 11 字节二进制帧：

| 字节 | 含义 |
|---|---|
| 0 | 帧头 `0x7B` |
| 1–2 | 保留字节，当前为 0 |
| 3–4 | `v × 1000`，有符号 16 位、大端序 |
| 5–6 | Y 方向速度，当前为 0 |
| 7–8 | `w × 1000`，有符号 16 位、大端序 |
| 9 | 字节 0–8 的逐字节 XOR 校验 |
| 10 | 帧尾 `0x7D` |

## 5. 当前控制流程

```text
红外串口帧
    ↓
receiver.read_ir_digital() → [x1, ..., x8]
    ↓
calculator.update_line_error() → e（cm）
    ↓
calculator.update() → w（rad/s）
    ↓
sender.send_command(v=固定值, w=PID 输出)
```

全白表示丢线，红外帧超时也表示数据失效；这两种情况控制器都会发送 `v=0, w=0` 的停车帧。按 `Ctrl+C` 退出时同样发送停车帧，并关闭红外模块输出。