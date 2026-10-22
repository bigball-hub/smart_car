"""
receiver.py — STM32 串口信号接收器

输入：
  - 已打开的 pyserial 串口对象
  - STM32 每行一条 JSON,以换行符结尾

输出：
  - read_packet() 返回解析后的 dict;无有效数据时返回 None

注意：
  - 不在本模块里打开串口，便于与发送器共享同一个串口连接。
"""
import json
import re
import time


REQUIRED_KEYS = ("timestamp", "stop_flag", "speed")
IR_FRAME_RE = re.compile(r"^\$D,(.*)#$")
IR_VALUE_RE = re.compile(r"x([1-8]):([01])")


class IRFrameParser:
    """缓存并解析红外模块的 $D,x1:0,...,x8:1# 数据帧。"""

    def __init__(self):
        self.buffer = ""

    def feed(self, data):
        self.buffer += data.decode("ascii", errors="ignore")
        digital_frames = []

        while True:
            start = self.buffer.find("$")
            if start < 0:
                self.buffer = ""
                break
            end = self.buffer.find("#", start + 1)
            if end < 0:
                self.buffer = self.buffer[start:]
                break

            frame = self.buffer[start:end + 1]
            self.buffer = self.buffer[end + 1:]
            match = IR_FRAME_RE.fullmatch(frame)
            if not match:
                continue

            values = {int(index): int(value)
                      for index, value in IR_VALUE_RE.findall(match.group(1))}
            if set(values) == set(range(1, 9)):
                digital_frames.append([values[i] for i in range(1, 9)])

        if len(self.buffer) > 256:
            self.buffer = self.buffer[-256:]
        return digital_frames


def read_ir_digital(serial_port, frame_parser):
    """读取红外串口数据，返回最新一组 x1 到 x8 的 0/1；暂无完整帧时返回 None。

    调用方需创建并重复传入同一个 IRFrameParser，以便拼接分段到达的数据帧。
    """
    try:
        waiting = serial_port.in_waiting
        raw = serial_port.read(waiting if waiting > 0 else 1)
        frames = frame_parser.feed(raw)
        return frames[-1] if frames else None
    except Exception as exc:
        print(f"[接收器] 红外串口读取异常：{exc}")
        return None


def read_packet(serial_port, timeout_s=0.5):
    """读取并解析一条 JSON 数据；超时、格式错误或字段缺失时返回 None。"""
    try:
        raw = serial_port.readline()  # 读取到换行符，或等到串口超时
        if not raw:
            return None  # 本次没有收到数据

        text = raw.decode("utf-8", errors="replace").strip()  # 字节转文本
        packet = json.loads(text)  # JSON 文本转字典

        if not isinstance(packet, dict):  # 顶层必须是 JSON 对象
            print("[接收器] 丢弃数据：顶层不是 JSON 对象")
            return None

        if not all(key in packet for key in REQUIRED_KEYS):  # 检查关键字段
            print("[接收器] 丢弃数据：缺少必要字段")
            return None

        if not isinstance(packet["speed"], dict):  # speed 必须包含分量
            print("[接收器] 丢弃数据：speed 格式错误")
            return None

        # 规范化常用字段，避免后续模块收到无法转换的值。
        packet["stop_flag"] = int(packet["stop_flag"])
        packet["speed"]["x"] = float(packet["speed"].get("x", 0))
        packet["speed"]["y"] = float(packet["speed"].get("y", 0))
        packet["speed"]["z"] = float(packet["speed"].get("z", 0))
        packet["_received_at"] = time.monotonic()  # 本机接收时刻，用于检查数据是否过期
        return packet

    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        print(f"[接收器] 丢弃无效数据：{exc}")
        return None
    except Exception as exc:
        print(f"[接收器] 串口读取异常：{exc}")
        return None
