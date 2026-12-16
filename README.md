# 红外与视觉双模巡线控制

本项目通过红外传感器或摄像头识别路线，计算转向角速度，并通过 USART1 二进制协议向 STM32 发送线速度 `v` 和角速度 `w`。

## 实车循线演示

[![小车沿黑线过弯，点击查看跟拍视频](images/car-preview.jpg)](images/car-84s.mp4)

[▶ 查看纯视觉循线跟拍视频（1 分 24 秒）](images/car-84s.mp4)

## 纯视觉循线

安装依赖后，按实际设备修改串口和相机编号。启动后小车会直接接收运动指令，按 `q` 或 `Esc` 停车退出。

```powershell
python -m pip install pyserial opencv-python numpy
python pure_vision_controller.py --motor-port COM9 --camera 1
```

`vision_line_track.py` 识别黑线并计算转向量，`sender.py` 向 STM32 发送控制帧。检测到有效轨迹时以 0.1 m/s 巡线，丢线时切换到差速搜索，重新识别到轨迹后恢复巡线。

## 文件说明

| 文件 | 用途 |
|---|---|
| `IR_line_track.py` | 解析红外数字量帧，并提供八路数字量到横向偏差的计算函数 |
| `vision_line_track.py` | 摄像头图像处理、轨迹识别、视觉 PID 和视觉转向量到 `w` 的换算 |
| `receiver.py` | 接收并解析红外模块数据帧；也保留 STM32 JSON 遥测接收函数 |
| `calculator.py` | 根据红外偏差计算角速度 |
| `sender.py` | 将线速度和角速度编码成 STM32 11 字节控制帧并发送 |
| `controller.py` | 协调红外、视觉、PID 和 STM32 串口，运行巡线控制 |
| `function_test/` | 红外偏差、USART1 指令等独立测试脚本 |
| `IR_LINE_TRACKING.md` | 红外输出、偏差和红外 PID 算法说明 |
| `VISION_LINE_TRACKING.md` | 视觉图像处理、误差、PID 和角速度换算说明 |

## 控制器工作方式

运行 `controller.py` 后，控制器打开 STM32 电机串口、红外模块串口和摄像头：

1. 红外模块有有效黑线数据时，优先使用红外数据计算转向角速度。
2. 红外没有有效结果（包括没有完整帧或全白丢线）时，使用视觉检测结果计算转向角速度。
3. 红外和视觉都没有检测到路线时，发送零线速度、零角速度停车帧。
4. 按 `Ctrl+C` 或视觉窗口按 `q`/`Esc` 退出时，发送停车帧并关闭红外模块输出。

当前前进线速度固定为 `0.2 m/s`。视觉模块中 `calculate_speed()` 返回的是整数速度建议，当前控制器没有使用它。控制频率受红外输出、摄像头帧率、串口读取和 `CONTROL_PERIOD_S` 共同影响。

## 环境准备

建议使用 Python 3.10 或更新版本。安装依赖：

```powershell
python -m pip install pyserial opencv-python numpy
```

Linux 环境可使用：

```bash
python3 -m pip install pyserial opencv-python numpy
ls /dev/ttyUSB* /dev/ttyACM*
```

## 运行前配置

编辑 `controller.py` 文件顶部配置，设置实际设备：

```python
MOTOR_PORT = "COM9"  # STM32 电机控制串口
IR_PORT = "COM8"     # 红外模块串口
CAMERA_ID = vision.CAMERA_ID
```

Windows 串口示例为 `COM12`；Linux 通常为 `/dev/ttyACM0` 或 `/dev/ttyUSB0`。摄像头编号应与系统实际设备对应。确认电机板和红外模块使用两个独立串口，并关闭占用它们的串口助手或其他程序。

同时按车辆情况检查以下参数：

- `FORWARD_SPEED_MPS`：固定前进线速度，当前为 `0.2 m/s`。
- `MAX_ANGULAR_RADPS`：转向角速度最大值，当前为 `0.4 rad/s`。
- `IR_KP`、`IR_KI`、`IR_KD`：红外 PID 参数。
- `vision_line_track.py` 中的摄像头分辨率、ROI、视觉 PID 参数和 `STEER_SIGN`。

若摄像头输出左右拼接的双目画面，保持 `STEREO_SIDE_BY_SIDE = True`；摄像头只输出单目左图时设为 `False`。

## 启动

在项目根目录运行：

```powershell
python controller.py
```

也可以指定设备：

```powershell
python controller.py --motor-port COM9 --ir-port COM8 --camera 1
```

Linux 示例：

```bash
python3 controller.py --motor-port /dev/ttyACM0 --ir-port /dev/ttyUSB0 --camera 0
```

## STM32 控制帧

`sender.py` 发送固定 11 字节二进制帧：

| 字节 | 内容 |
|---|---|
| 0 | 帧头 `0x7B` |
| 1 | 0 为正常模式，1 为差速搜索 |
| 2 | 保留字节，当前为 0 |
| 3–4 | `v × 1000`，有符号 16 位大端序 |
| 5–6 | Y 方向速度，当前为 0 |
| 7–8 | `w × 1000`，有符号 16 位大端序 |
| 9 | 字节 0–8 的 XOR 校验 |
| 10 | 帧尾 `0x7D` |

该格式必须与 STM32 固件接收逻辑一致。项目约定正 `w` 表示左转；红外和视觉输出都按“偏差为正时向右修正”反转角速度符号。

## 测试脚本

从项目根目录运行红外偏差实时测试：

```powershell
python function_test/test_ir_line_error.py --port COM8
```

USART1 手动速度测试脚本位于 `function_test/stm32_left_right_test.py`。脚本需加 `--enable` 才会实际发送；该脚本会控制车辆。

## 硬件操作注意事项

控制器的 `sender.send_command()` 当前默认实际写入串口，不是预览模式。首次运行前请架空驱动轮，确认串口、速度单位、转向符号和 STM32 接收协议正确，并确保可以立即关闭电机使能。不要同时运行其他会向同一电机串口发送数据的程序。

## 实车与项目图片

![项目照片 1](images/微信图片_20261216114126_64_62.jpg)

![项目照片 2](images/微信图片_20261216114204_66_62.png)

![项目照片 3](images/微信图片_20261216114256_67_62.jpg)
