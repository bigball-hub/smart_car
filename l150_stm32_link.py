#!/usr/bin/env python3
"""L150 C10B STM32 <-> onboard-computer serial link.

This file matches the protocol implemented by the selected firmware:
    烧录固件/L150_C10B_简单测试_MiniBalance_20260525.hex

The matching STM32 source is the UART4 protocol in User/HARDWARE/usartx/usartx.c.
UART settings: 115200 baud, 8 data bits, no parity, 1 stop bit (8N1).

The application calls ``set_command(v, w)`` repeatedly.  ``v`` is forward
velocity in m/s and ``w`` is yaw angular velocity in rad/s.  For the Ackermann
vehicle the STM32 firmware converts (v, w) to a steering angle itself.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import threading
import time
from dataclasses import asdict, dataclass
from typing import Callable, Optional


FRAME_HEADER = 0x7B
FRAME_TAIL = 0x7D
COMMAND_SIZE = 11
TELEMETRY_SIZE = 24


def xor_checksum(data: bytes | bytearray) -> int:
    value = 0
    for byte in data:
        value ^= byte
    return value


def _scaled_int16(value: float, scale: float = 1000.0) -> int:
    if not math.isfinite(value):
        raise ValueError("速度命令必须是有限数")
    raw = int(round(value * scale))
    return max(-32768, min(32767, raw))


def build_command_frame(linear_x_mps: float, angular_z_radps: float) -> bytes:
    """Build the exact 11-byte command accepted by STM32 UART4.

    Bytes 1..2 are reserved by this firmware. Y velocity is unused by L150.
    All signed values are big-endian int16 and enlarged 1000 times.
    """
    frame = bytearray(COMMAND_SIZE)
    frame[0] = FRAME_HEADER
    frame[1] = 0
    frame[2] = 0
    frame[3:5] = struct.pack(">h", _scaled_int16(linear_x_mps))
    frame[5:7] = struct.pack(">h", 0)
    frame[7:9] = struct.pack(">h", _scaled_int16(angular_z_radps))
    frame[9] = xor_checksum(frame[:9])
    frame[10] = FRAME_TAIL
    return bytes(frame)


@dataclass(frozen=True)
class VehicleTelemetry:
    timestamp_monotonic: float
    motor_disabled: bool
    linear_x_mps: float
    linear_y_mps: float
    angular_z_radps: float
    accel_x_raw: int
    accel_y_raw: int
    accel_z_raw: int
    gyro_x_firmware: int
    gyro_y_firmware: int
    gyro_z_firmware: int
    voltage_field_raw: int
    voltage_v_by_firmware_comment: float


def parse_telemetry_frame(frame: bytes) -> VehicleTelemetry:
    """Validate and decode one 24-byte STM32 telemetry frame.

    Speed fields have reliable SI scaling in the vendor source.  IMU fields
    are intentionally kept in the firmware's own representation because that
    source scales gyro X/Y but not gyro Z.  The voltage source expression also
    appears capable of int16 overflow, so both its raw value and the value
    implied by the firmware comment are exposed.
    """
    if len(frame) != TELEMETRY_SIZE:
        raise ValueError(f"遥测帧长度应为 {TELEMETRY_SIZE}，实际为 {len(frame)}")
    if frame[0] != FRAME_HEADER or frame[-1] != FRAME_TAIL:
        raise ValueError("遥测帧头或帧尾错误")
    if frame[22] != xor_checksum(frame[:22]):
        raise ValueError("遥测帧 XOR 校验错误")

    values = struct.unpack(">10h", frame[2:22])
    vx, vy, wz, ax, ay, az, gx, gy, gz, voltage = values
    return VehicleTelemetry(
        timestamp_monotonic=time.monotonic(),
        motor_disabled=bool(frame[1]),
        linear_x_mps=vx / 1000.0,
        linear_y_mps=vy / 1000.0,
        angular_z_radps=wz / 1000.0,
        accel_x_raw=ax,
        accel_y_raw=ay,
        accel_z_raw=az,
        gyro_x_firmware=gx,
        gyro_y_firmware=gy,
        gyro_z_firmware=gz,
        voltage_field_raw=voltage,
        voltage_v_by_firmware_comment=voltage / 1000.0,
    )


class TelemetryStreamParser:
    """Recover valid 24-byte frames from an arbitrary serial byte stream."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self.bad_frames = 0

    def feed(self, data: bytes) -> list[VehicleTelemetry]:
        self._buffer.extend(data)
        packets: list[VehicleTelemetry] = []

        while True:
            try:
                start = self._buffer.index(FRAME_HEADER)
            except ValueError:
                self._buffer.clear()
                break

            if start:
                del self._buffer[:start]
            if len(self._buffer) < TELEMETRY_SIZE:
                break

            candidate = bytes(self._buffer[:TELEMETRY_SIZE])
            try:
                packet = parse_telemetry_frame(candidate)
            except ValueError:
                self.bad_frames += 1
                del self._buffer[0]
                continue

            packets.append(packet)
            del self._buffer[:TELEMETRY_SIZE]

        return packets


class L150SerialLink:
    """Threaded link suitable for a perception/control main loop.

    The transmit thread sends at 20 Hz.  If ``set_command`` is not refreshed
    before ``command_timeout_s``, the computer starts sending zero velocity.
    Note that the selected STM32 firmware itself has no link-loss watchdog.
    """

    def __init__(
        self,
        port: str,
        *,
        baudrate: int = 115200,
        command_rate_hz: float = 20.0,
        command_timeout_s: float = 0.25,
        max_linear_mps: float = 0.8,
        max_angular_radps: float = 2.0,
        on_telemetry: Optional[Callable[[VehicleTelemetry], None]] = None,
    ) -> None:
        if not math.isfinite(command_rate_hz) or command_rate_hz <= 0:
            raise ValueError("command_rate_hz 必须是大于 0 的有限数")
        if not math.isfinite(command_timeout_s) or command_timeout_s <= 0:
            raise ValueError("command_timeout_s 必须是大于 0 的有限数")
        if not math.isfinite(max_linear_mps) or max_linear_mps <= 0:
            raise ValueError("max_linear_mps 必须是大于 0 的有限数")
        if not math.isfinite(max_angular_radps) or max_angular_radps <= 0:
            raise ValueError("max_angular_radps 必须是大于 0 的有限数")

        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise RuntimeError("缺少 pyserial，请执行: python -m pip install pyserial") from exc

        self._serial = serial.Serial(
            port=port,
            baudrate=baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.02,
            write_timeout=0.1,
        )
        self._period = 1.0 / command_rate_hz
        self._timeout = command_timeout_s
        self._max_linear = abs(max_linear_mps)
        self._max_angular = abs(max_angular_radps)
        self._on_telemetry = on_telemetry
        self._parser = TelemetryStreamParser()
        self._command_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._linear = 0.0
        self._angular = 0.0
        self._last_command_time = 0.0
        self._latest: Optional[VehicleTelemetry] = None
        self._rx_packets = 0
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def latest(self) -> Optional[VehicleTelemetry]:
        with self._state_lock:
            return self._latest

    @property
    def rx_packets(self) -> int:
        with self._state_lock:
            return self._rx_packets

    @property
    def bad_frames(self) -> int:
        return self._parser.bad_frames

    def set_command(self, linear_x_mps: float, angular_z_radps: float) -> None:
        """Refresh the desired command; call this in every control iteration."""
        if not math.isfinite(linear_x_mps) or not math.isfinite(angular_z_radps):
            raise ValueError("控制算法输出的速度必须是有限数，不能是 NaN 或 Inf")
        linear = max(-self._max_linear, min(self._max_linear, linear_x_mps))
        angular = max(-self._max_angular, min(self._max_angular, angular_z_radps))
        with self._command_lock:
            self._linear = linear
            self._angular = angular
            self._last_command_time = time.monotonic()

    def stop_motion(self) -> None:
        self.set_command(0.0, 0.0)

    def start(self) -> None:
        if self._threads:
            return
        self._stop_event.clear()
        self.stop_motion()
        self._threads = [
            threading.Thread(target=self._rx_loop, name="l150-rx", daemon=True),
            threading.Thread(target=self._tx_loop, name="l150-tx", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def close(self) -> None:
        # Stop worker writes first, then make zero velocity the final wire value.
        self._stop_event.set()
        for thread in self._threads:
            thread.join(timeout=0.5)
        self._threads.clear()

        # Send several stop frames before closing, even if a worker thread failed.
        stop_frame = build_command_frame(0.0, 0.0)
        for _ in range(3):
            try:
                with self._write_lock:
                    self._serial.write(stop_frame)
                    self._serial.flush()
            except Exception:
                break
            time.sleep(0.02)
        self._serial.close()

    def __enter__(self) -> "L150SerialLink":
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _tx_loop(self) -> None:
        next_send = time.monotonic()
        while not self._stop_event.is_set():
            now = time.monotonic()
            with self._command_lock:
                stale = (now - self._last_command_time) > self._timeout
                linear = 0.0 if stale else self._linear
                angular = 0.0 if stale else self._angular
            try:
                with self._write_lock:
                    self._serial.write(build_command_frame(linear, angular))
            except Exception:
                self._stop_event.set()
                raise

            next_send += self._period
            wait_s = max(0.0, next_send - time.monotonic())
            self._stop_event.wait(wait_s)
            if wait_s == 0.0:
                next_send = time.monotonic()

    def _rx_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                data = self._serial.read(self._serial.in_waiting or 1)
            except Exception:
                self._stop_event.set()
                raise
            if not data:
                continue
            for packet in self._parser.feed(data):
                with self._state_lock:
                    self._latest = packet
                    self._rx_packets += 1
                if self._on_telemetry is not None:
                    self._on_telemetry(packet)


def _make_test_telemetry() -> bytes:
    frame = bytearray(TELEMETRY_SIZE)
    frame[0] = FRAME_HEADER
    frame[1] = 0
    frame[2:22] = struct.pack(">10h", 123, 0, -456, 1, -2, 3, -4, 5, -6, 12000)
    frame[22] = xor_checksum(frame[:22])
    frame[23] = FRAME_TAIL
    return bytes(frame)


def run_self_test() -> None:
    expected_command = bytes.fromhex("7b0000007b0000fe0cf27d")
    actual_command = build_command_frame(0.123, -0.500)
    assert actual_command == expected_command, actual_command.hex(" ")

    parser = TelemetryStreamParser()
    packets = parser.feed(b"\x00\xff" + _make_test_telemetry()[:7])
    assert packets == []
    packets = parser.feed(_make_test_telemetry()[7:])
    assert len(packets) == 1
    packet = packets[0]
    assert packet.linear_x_mps == 0.123
    assert packet.angular_z_radps == -0.456
    assert packet.voltage_field_raw == 12000
    print("协议自检通过")
    print("示例命令帧:", actual_command.hex(" "))
    print("示例遥测:", json.dumps(asdict(packet), ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="L150 STM32 UART4 通讯与安全测试")
    parser.add_argument("--port", help="串口，例如 Windows 的 COM8 或 Linux 的 /dev/ttyUSB0")
    parser.add_argument("--self-test", action="store_true", help="不连接硬件，仅检查协议编解码")
    parser.add_argument("--linear", type=float, default=0.0, help="前进速度 m/s")
    parser.add_argument("--angular", type=float, default=0.0, help="目标偏航角速度 rad/s")
    parser.add_argument("--duration", type=float, default=0.0, help="运动命令持续秒数；0 表示只监视")
    parser.add_argument(
        "--enable-motion",
        action="store_true",
        help="允许发送非零命令；测试前必须架空驱动轮",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.port:
        parser.error("连接硬件时必须指定 --port")
    moving = abs(args.linear) > 1e-9 or abs(args.angular) > 1e-9
    if moving and not args.enable_motion:
        parser.error("非零速度必须同时给出 --enable-motion")
    if moving and args.duration <= 0:
        parser.error("非零速度必须设置大于 0 的 --duration")

    print("已打开串口；默认持续发送零速度。按 Ctrl+C 停止。")
    start = time.monotonic()
    next_print = start
    with L150SerialLink(args.port) as link:
        try:
            while True:
                now = time.monotonic()
                if moving and now - start < args.duration:
                    link.set_command(args.linear, args.angular)
                elif moving:
                    link.stop_motion()
                    time.sleep(0.3)
                    print("运动测试结束，已发送零速度。")
                    break
                else:
                    link.stop_motion()

                if now >= next_print:
                    state = link.latest
                    if state is None:
                        print("尚未收到 STM32 的有效 24 字节遥测帧")
                    else:
                        print(json.dumps(asdict(state), ensure_ascii=False))
                    next_print = now + 0.2
                time.sleep(0.01)
        except KeyboardInterrupt:
            print("\n正在发送停车帧并关闭串口……")


if __name__ == "__main__":
    main()
