#!/usr/bin/env python3
#需将电脑用usb线连接stm32，stm32上电，电脑上运行此程序
"""L150 C10B：通过 USART1 测试低速左转、右转。

协议严格对应固件 User/HARDWARE/usartx/usartx.c 的 USART1_IRQHandler：
11 字节、0x7B 帧头、字节 0~8 XOR 校验、0x7D 帧尾。
"""

from __future__ import annotations

import argparse
import struct
import sys
import time


FRAME_HEADER = 0x7B
FRAME_TAIL = 0x7D
COMMAND_SIZE = 11


def xor_checksum(data: bytes | bytearray) -> int:
    """与固件 Check_Sum(9, 0) 相同：逐字节异或。"""
    value = 0
    for byte in data:
        value ^= byte
    return value


def build_command(linear_x_mps: float, angular_z_radps: float) -> bytes:
    """构造固件可接收的线速度/偏航角速度命令。"""
    vx = int(round(linear_x_mps * 1000.0))
    wz = int(round(angular_z_radps * 1000.0))
    if not (-32768 <= vx <= 32767 and -32768 <= wz <= 32767):
        raise ValueError("速度超出协议 int16 范围")

    frame = bytearray(COMMAND_SIZE)
    frame[0] = FRAME_HEADER
    # 字节 1、2 以及 Y 速度（5、6）在当前 STM32 接收代码中没有使用。
    frame[3:5] = struct.pack(">h", vx)
    frame[7:9] = struct.pack(">h", wz)
    frame[9] = xor_checksum(frame[:9])
    frame[10] = FRAME_TAIL
    return bytes(frame)


def send_for(ser, linear_x_mps: float, angular_z_radps: float, seconds: float) -> None:
    """以 20 Hz 连续发送，避免机载控制端只发送一次造成不可预期状态。"""
    frame = build_command(linear_x_mps, angular_z_radps)
    print(
        f"发送 {seconds:.1f} s：v={linear_x_mps:+.3f} m/s，"
        f"w={angular_z_radps:+.3f} rad/s，帧={frame.hex(' ')}"
    )
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        ser.write(frame)
        ser.flush()
        time.sleep(0.05)  # 与 STM32 的 50 ms 控制/发送节拍相同


def stop(ser) -> None:
    """连续发送三帧零速度，确保车能停下。"""
    stop_frame = build_command(0.0, 0.0)
    for _ in range(3):
        ser.write(stop_frame)
        ser.flush()
        time.sleep(0.05)
    print("已发送停车帧。")


def main() -> int:
    parser = argparse.ArgumentParser(description="L150 USART1 手动输入线速度 v 和角速度 w")
    parser.add_argument("--port", default="/dev/ttyACM0", help="Linux 例：/dev/ttyACM0；Windows 例：COM7")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--duration", type=float, default=1.0, help="每组速度持续发送秒数")
    parser.add_argument("--enable", action="store_true", help="真正写入串口；省略时仅显示帧预览")
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration 必须大于 0")

    print("输入 v（线速度 m/s）和 w（角速度 rad/s），例如：0.05 0.3")
    print("正 w 通常表示左转，负 w 通常表示右转；输入 q 退出。")
    if not args.enable:
        print("当前是预览模式，不会打开串口或驱动车辆；加 --enable 才会发送。")

    ser = None
    if args.enable:
        try:
            import serial
        except ImportError:
            print("缺少 pyserial：python3 -m pip install pyserial", file=sys.stderr)
            return 1
        print("警告：将实际控制小车。请确认车轮悬空，并确保电机使能可随时关闭。")
        try:
            ser = serial.Serial(args.port, args.baud, timeout=0.1, write_timeout=0.2)
            stop(ser)
        except Exception as exc:
            print(f"串口打开失败：{exc}", file=sys.stderr)
            return 1

    try:
        while True:
            entry = input("输入 v w（或 q 退出）: ").strip()
            if entry.lower() in ("q", "quit", "exit"):
                break
            try:
                values = entry.replace(",", " ").split()
                if len(values) != 2:
                    raise ValueError("请输入两个数：先 v，再 w")
                linear_x_mps, angular_z_radps = map(float, values)
                frame = build_command(linear_x_mps, angular_z_radps)
            except ValueError as exc:
                print(f"输入无效：{exc}")
                continue

            if ser is None:
                print(f"预览 v={linear_x_mps:+.3f} m/s，w={angular_z_radps:+.3f} rad/s，帧={frame.hex(' ')}")
            else:
                send_for(ser, linear_x_mps, angular_z_radps, args.duration)
                stop(ser)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C。")
    finally:
        if ser is not None:
            stop(ser)
            ser.close()
    print("手动测试结束。")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
