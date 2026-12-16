"""按 STM32 USART1 协议打包并发送控制帧。"""
import struct

FRAME_HEADER = 0x7B  # 帧头
FRAME_TAIL = 0x7D  # 帧尾


def _to_int16(value: float) -> int:  # 将物理量缩放为有符号 16 位整数
    scaled = int(round(float(value) * 1000))  # 按协议乘以 1000 并四舍五入
    return max(-32768, min(32767, scaled))  # 限制在 int16 可表示范围内


def build_frame(linear_x_mps: float = 0.0,
                angular_z_radps: float = 0.0,
                differential: bool = False) -> bytes:  # 构造 11 字节控制帧
    vx = _to_int16(linear_x_mps)  # 转换前进/后退速度
    vz = _to_int16(angular_z_radps)  # 转换转向角速度

    frame = bytearray(11)  # 创建固定长度帧
    frame[0] = FRAME_HEADER  # 写入帧头
    frame[1] = 1 if differential else 0  # 0=Ackermann, 1=explicit differential
    frame[2] = 0  # reserved
    frame[3:5] = struct.pack(">h", vx)  # 写入大端序 X 速度
    frame[5:7] = b"\x00\x00"  # 写入当前未使用的 Y 速度
    frame[7:9] = struct.pack(">h", vz)  # 写入大端序 Z 角速度
    for value in frame[:9]:  # 遍历校验覆盖的前九个字节
        frame[9] ^= value  # 计算逐字节 XOR 校验
    frame[10] = FRAME_TAIL  # 写入帧尾
    return bytes(frame)  # 返回不可变字节帧


def send_command(serial_port, linear_x_mps: float = 0.0,
                 angular_z_radps: float = 0.0, enabled: bool = True,
                 differential: bool = False) -> bytes:
    """发送控制帧；enabled=False 时只打印十六进制预览。"""
    frame = build_frame(linear_x_mps, angular_z_radps, differential=differential)
    preview = " ".join(f"{value:02X}" for value in frame)  # 格式化帧内容供检查
    if not enabled:  # 默认保持预览模式
        print(f"[发送器-预览，未发送] {preview}")  # 打印十六进制帧
        return frame  # 返回帧供调用方检查
    serial_port.write(frame)  # 将二进制帧写入串口
    serial_port.flush()  # 等待串口发送缓冲区刷新
    print(f"[发送器-已发送] {preview}")  # 打印已发送帧
    return frame  # 返回实际发送的帧
