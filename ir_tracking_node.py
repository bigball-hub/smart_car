"""八路红外巡线感知节点。

依据项目协议：
  主机发送 $校准开关,模拟值开关,数字值开关#
  模块返回 $D,x1:0,...,x8:1# 或 $A,x1:1234,...,x8:4096#

项目例程规定 x1 到 x8 从左到右，数字值 0 表示黑线，1 表示白底。
本节点只输出感知结果和控制建议，不直接控制电机。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import asdict, dataclass
from typing import Optional


BAUDRATE = 115200
ENABLE_BOTH_COMMAND = b"$0,1,1#"
DISABLE_OUTPUT_COMMAND = b"$0,0,0#"
ENTER_CALIBRATION_COMMAND = b"$1,0,0#"

# x1 到 x8 从左到右；中心在 x4、x5 之间。
SENSOR_POSITIONS = (-1.0, -5 / 7, -3 / 7, -1 / 7,
                    1 / 7, 3 / 7, 5 / 7, 1.0)
FRAME_TIMEOUT_S = 0.25
ANALOG_TIMEOUT_S = 0.25
FILTER_ALPHA = 0.35
MAX_SUGGESTED_ANGULAR_RADPS = 0.60

FRAME_RE = re.compile(r"^\$([DA]),(.*)#$")
VALUE_RE = re.compile(r"x([1-8]):(-?\d+)")


@dataclass
class TrackingStatus:
    timestamp: float
    digital: Optional[list[int]]
    analog: Optional[list[int]]
    line_detected: bool
    lost_line: bool
    intersection_or_all_black: bool
    active_black_count: int
    line_error: Optional[float]
    line_error_filtered: Optional[float]
    error_rate: float
    confidence: float
    sensor_stale: bool
    suggested_linear_scale: float
    suggested_angular_radps: float


class ModuleFrameParser:
    """从任意串口字节块中恢复以 $ 开始、# 结束的完整帧。"""

    def __init__(self) -> None:
        self.buffer = ""

    def feed(self, data: bytes) -> list[str]:
        self.buffer += data.decode("ascii", errors="ignore")
        frames: list[str] = []
        while True:
            start = self.buffer.find("$")
            if start < 0:
                self.buffer = ""
                break
            end = self.buffer.find("#", start + 1)
            if end < 0:
                self.buffer = self.buffer[start:]
                if len(self.buffer) > 256:
                    self.buffer = self.buffer[-256:]
                break
            frames.append(self.buffer[start:end + 1])
            self.buffer = self.buffer[end + 1:]
        return frames


def parse_frame(frame: str) -> tuple[str, list[int]]:
    match = FRAME_RE.fullmatch(frame.strip())
    if not match:
        raise ValueError(f"帧格式错误: {frame!r}")
    kind = match.group(1)
    found = {int(index): int(value)
             for index, value in VALUE_RE.findall(match.group(2))}
    if set(found) != set(range(1, 9)):
        raise ValueError(f"帧中没有完整的x1-x8: {frame!r}")
    values = [found[index] for index in range(1, 9)]
    if kind == "D" and any(value not in (0, 1) for value in values):
        raise ValueError(f"数字值只能是0或1: {frame!r}")
    if kind == "A" and any(not 0 <= value <= 4096 for value in values):
        raise ValueError(f"模拟值超出0-4096: {frame!r}")
    return kind, values


class IRTrackingProcessor:
    def __init__(self) -> None:
        self.digital: Optional[list[int]] = None
        self.analog: Optional[list[int]] = None
        self.digital_time = 0.0
        self.analog_time = 0.0
        self.filtered_error: Optional[float] = None
        self.last_error = 0.0
        self.last_error_time = time.monotonic()

    def update(self, kind: str, values: list[int], now: float) -> None:
        if kind == "D":
            self.digital = values
            self.digital_time = now
        elif kind == "A":
            self.analog = values
            self.analog_time = now

    @staticmethod
    def _digital_strength(digital: list[int]) -> list[float]:
        # 项目例程：0=黑线，1=白底。
        return [float(1 - value) for value in digital]

    @staticmethod
    def _analog_strength(analog: list[int], digital: list[int]) -> tuple[list[float], float]:
        """利用数字结果自动判断模拟值极性，返回黑线强度和对比度。"""
        black = [a for a, d in zip(analog, digital) if d == 0]
        white = [a for a, d in zip(analog, digital) if d == 1]
        lo, hi = min(analog), max(analog)
        span = float(hi - lo)
        if not black or not white or span < 8.0:
            return IRTrackingProcessor._digital_strength(digital), 0.0

        black_mean = sum(black) / len(black)
        white_mean = sum(white) / len(white)
        if black_mean < white_mean:
            strength = [(hi - value) / span for value in analog]
        else:
            strength = [(value - lo) / span for value in analog]
        contrast = min(abs(black_mean - white_mean) / 4096.0 * 4.0, 1.0)
        return [min(max(value, 0.0), 1.0) for value in strength], contrast

    def status(self, now: Optional[float] = None) -> TrackingStatus:
        now = time.monotonic() if now is None else now
        stale = self.digital is None or now - self.digital_time > FRAME_TIMEOUT_S
        if stale:
            return TrackingStatus(
                timestamp=time.time(), digital=self.digital, analog=self.analog,
                line_detected=False, lost_line=True,
                intersection_or_all_black=False, active_black_count=0,
                line_error=None, line_error_filtered=self.filtered_error,
                error_rate=0.0, confidence=0.0, sensor_stale=True,
                suggested_linear_scale=0.0, suggested_angular_radps=0.0,
            )

        assert self.digital is not None
        active_count = sum(1 for value in self.digital if value == 0)
        lost_line = active_count == 0
        intersection = active_count >= 6
        line_detected = not lost_line

        analog_fresh = (
            self.analog is not None
            and now - self.analog_time <= ANALOG_TIMEOUT_S
        )
        if analog_fresh:
            assert self.analog is not None
            strengths, contrast = self._analog_strength(self.analog, self.digital)
            # 数字黑线状态提供最低权重，防止模拟噪声把线位置拉走。
            digital_strength = self._digital_strength(self.digital)
            agreement = sum(
                (analog_value >= 0.5) == (digital_value >= 0.5)
                for analog_value, digital_value
                in zip(strengths, digital_strength)
            )
            if agreement >= 6:
                strengths = [0.75 * a + 0.25 * d
                             for a, d in zip(strengths, digital_strength)]
            else:
                # A/D帧可能来自相邻采样时刻；不一致时以模块校准后的数字值为准。
                strengths = digital_strength
                contrast = 0.0
        else:
            strengths = self._digital_strength(self.digital)
            contrast = 0.0

        total_strength = sum(strengths)
        if lost_line or total_strength <= 1e-6:
            raw_error: Optional[float] = None
            confidence = 0.0
        else:
            raw_error = sum(position * strength for position, strength
                            in zip(SENSOR_POSITIONS, strengths)) / total_strength
            # 正值表示黑线位于车体右侧，负值表示位于左侧。
            pattern_confidence = 1.0 if 1 <= active_count <= 3 else 0.45
            confidence = min(1.0, 0.45 + 0.35 * contrast) * pattern_confidence

        if raw_error is not None:
            if self.filtered_error is None:
                self.filtered_error = raw_error
            else:
                self.filtered_error += FILTER_ALPHA * (raw_error - self.filtered_error)
            dt = max(now - self.last_error_time, 1e-3)
            error_rate = (self.filtered_error - self.last_error) / dt
            error_rate = min(max(error_rate, -5.0), 5.0)
            self.last_error = self.filtered_error
            self.last_error_time = now
        else:
            error_rate = 0.0

        if lost_line:
            speed_scale = 0.0
            suggested_angular = 0.0
        elif intersection:
            # 交叉线的走向应由任务状态机决定，节点仅建议低速。
            speed_scale = 0.25
            suggested_angular = 0.0
        else:
            error = self.filtered_error or 0.0
            speed_scale = max(0.30, 1.0 - 0.70 * abs(error))
            # 融合层约定：正角速度为左转；线在右侧时应向右修正。
            suggested_angular = -(0.55 * error + 0.025 * error_rate)
            suggested_angular = min(
                max(suggested_angular, -MAX_SUGGESTED_ANGULAR_RADPS),
                MAX_SUGGESTED_ANGULAR_RADPS,
            )

        return TrackingStatus(
            timestamp=time.time(),
            digital=list(self.digital),
            analog=list(self.analog) if self.analog is not None else None,
            line_detected=line_detected,
            lost_line=lost_line,
            intersection_or_all_black=intersection,
            active_black_count=active_count,
            line_error=raw_error,
            line_error_filtered=self.filtered_error,
            error_rate=error_rate,
            confidence=confidence,
            sensor_stale=False,
            suggested_linear_scale=speed_scale,
            suggested_angular_radps=suggested_angular,
        )


class IRSerialNode:
    def __init__(self, port: str, baudrate: int = BAUDRATE,
                 warmup_s: float = 20.0) -> None:
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("缺少pyserial，请执行: pip install pyserial") from exc

        self.serial = serial.Serial(
            port=port,
            baudrate=baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.05,
            write_timeout=0.5,
        )
        self.parser = ModuleFrameParser()
        self.processor = IRTrackingProcessor()
        self.last_enable_time = 0.0

        if warmup_s > 0:
            print(f"等待红外探头稳定 {warmup_s:.1f}s...", file=sys.stderr)
            time.sleep(warmup_s)
        self.serial.reset_input_buffer()
        self.enable_output()

    def enable_output(self) -> None:
        self.serial.write(ENABLE_BOTH_COMMAND)
        self.serial.flush()
        self.last_enable_time = time.monotonic()

    def enter_calibration(self) -> None:
        self.serial.write(ENTER_CALIBRATION_COMMAND)
        self.serial.flush()

    def poll(self) -> TrackingStatus:
        waiting = self.serial.in_waiting
        data = self.serial.read(waiting if waiting > 0 else 1)
        now = time.monotonic()
        for frame in self.parser.feed(data):
            try:
                kind, values = parse_frame(frame)
            except ValueError as exc:
                print(f"丢弃错误帧: {exc}", file=sys.stderr)
                continue
            self.processor.update(kind, values, now)

        status = self.processor.status(now)
        # 模块上电默认不发送；断流时重发启用命令，便于自动恢复。
        if status.sensor_stale and now - self.last_enable_time >= 1.0:
            self.enable_output()
        return status

    def close(self) -> None:
        try:
            self.serial.write(DISABLE_OUTPUT_COMMAND)
            self.serial.flush()
        finally:
            self.serial.close()


def run_demo() -> None:
    """不接硬件也能检查解析、方向和丢线状态。"""
    parser = ModuleFrameParser()
    processor = IRTrackingProcessor()
    samples = (
        b"noise$D,x1:1,x2:1,x3:1,x4:0,x5:0,x6:1,x7:1,x8:1#",
        b"$A,x1:3500,x2:3400,x3:3300,x4:800,x5:900,x6:3350,x7:3450,x8:3500#",
        b"$D,x1:1,x2:1,x3:1,x4:1,x5:1,x6:0,x7:0,x8:1#",
        b"$D,x1:1,x2:1,x3:1,x4:1,x5:1,x6:1,x7:1,x8:1#",
    )
    for sample in samples:
        now = time.monotonic()
        for frame in parser.feed(sample):
            kind, values = parse_frame(frame)
            processor.update(kind, values, now)
        print(json.dumps(asdict(processor.status(now)), ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="八路红外巡线感知节点")
    parser.add_argument("--port", help="串口，例如COM8或/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=BAUDRATE)
    parser.add_argument("--warmup", type=float, default=20.0,
                        help="上电稳定等待秒数；已经稳定可设置为0")
    parser.add_argument("--demo", action="store_true", help="使用内置数据测试")
    args = parser.parse_args()

    if args.demo:
        run_demo()
        return
    if not args.port:
        parser.error("实际运行必须指定--port，例如 --port COM8")

    node = IRSerialNode(args.port, args.baud, args.warmup)
    last_print = 0.0
    try:
        while True:
            status = node.poll()
            now = time.monotonic()
            if now - last_print >= 0.05:
                print(json.dumps(asdict(status), ensure_ascii=False))
                last_print = now
    except KeyboardInterrupt:
        pass
    finally:
        node.close()


if __name__ == "__main__":
    main()
