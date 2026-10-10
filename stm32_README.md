# L150 STM32 与机载电脑通讯

本目录的程序严格对应已选择并烧录的固件：

`烧录固件/L150_C10B_简单测试_MiniBalance_20260525.hex`

它对应工程源码中的 UART4 协议，而不是另行假设的串口格式。

## 接线

STM32 UART4 使用 `PC10/TX` 和 `PC11/RX`，串口参数为 `115200, 8N1`。

使用 USB-TTL 调试时交叉连接：

- STM32 UART4 TX（PC10） -> USB-TTL RX
- STM32 UART4 RX（PC11） <- USB-TTL TX
- STM32 GND <-> USB-TTL GND

UART 是 TTL 电平，不是 RS-232 电平。不要把 USB-TTL 的 5V 电源脚接到 STM32 信号脚，也不要同时由多个电源向主板 5V 反向供电。机载电脑正式连接时同样是 TX/RX 交叉并共地；先确认其 UART 电平与主板接口兼容。

## 安装和运行

```powershell
python -m pip install pyserial
python .\l150_stm32_link.py --self-test
python .\l150_stm32_link.py --port COM8
```

第三条命令只发送零速度并显示 STM32 每 50 ms 返回的遥测，适合第一次联调。

架空驱动轮后，才能进行短时间运动测试：

```powershell
python .\l150_stm32_link.py --port COM8 --linear 0.10 --angular 0 --duration 1 --enable-motion
```

程序参数中的 `linear` 是 m/s，`angular` 是 rad/s。L150 是阿克曼车，STM32 固件会根据这两个量解算舵机转角，再由底层闭环产生电机 PWM；机载电脑不直接发送 PWM。

## 控制算法调用方式

```python
from l150_stm32_link import L150SerialLink

with L150SerialLink("/dev/ttyUSB0") as car:
    while True:
        # 这里替换为双目、红外等传感器融合和控制算法的输出。
        target_v = 0.15
        target_w = 0.0
        car.set_command(target_v, target_w)

        state = car.latest
        if state is not None:
            print(state.linear_x_mps, state.angular_z_radps)
```

`set_command()` 应由控制循环持续刷新。如果 0.25 秒未刷新，机载电脑程序会改发零速度。当前已烧录 STM32 固件自身没有通信超时停车逻辑，因此机载电脑掉电、程序崩溃或串口线断开时，STM32 可能保持最后一次非零目标；正式上车前应在 STM32 固件中补充独立的接收超时停车保护。

## 固件数据说明

- 下发：11 字节，帧头 `0x7B`，帧尾 `0x7D`，XOR 校验；线速度和角速度均放大 1000 后按大端有符号 16 位整数发送。
- 上报：24 字节，含电机使能状态、车体 X/Y/Z 速度、三轴加速度、三轴陀螺仪和电压字段。
- 速度字段可按 `/1000` 还原为 SI 单位。
- 原厂源码对 IMU 各轴的缩放不完全一致；电压字段的计算也有 16 位溢出疑点。因此程序保留这些字段的原始值，正式融合前应先修正 STM32 端的单位与缩放。

## 与项目源码的核对依据

- `User/HARDWARE/usart/bsp_usart.h`：UART4、115200 波特率、PC10/TX、PC11/RX。
- `User/HARDWARE/usart/bsp_usart.c`：8 数据位、1 停止位、无校验、无硬件流控。
- `User/HARDWARE/usartx/usartx.h`：帧头 `0x7B`、帧尾 `0x7D`、下发 11 字节、上报 24 字节。
- `User/HARDWARE/usartx/usartx.c`：有符号 16 位大端数据、放大/缩小 1000 倍、XOR 校验，以及阿克曼车型的 `(v,w)` 到舵角换算。
- `User/CONTROL/control.c`：UART4 每 50 ms 上报一次遥测。

已烧录 HEX 与上述工程 `Output/MiniBalance.hex` 的 SHA-256 完全一致，因此这套核对针对的就是当前选定固件，不是相似版本。
