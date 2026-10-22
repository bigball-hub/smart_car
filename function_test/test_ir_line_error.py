"""实时读取红外模块数字量并显示 calculate_error() 的计算结果。"""
import argparse
import sys
import time
from pathlib import Path

# 加入项目根目录，以便导入红外解析器和偏差计算函数。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from IR_line_track import (
    BAUDRATE,
    DISABLE_OUTPUT_COMMAND,
    ENABLE_DIGITAL_COMMAND,
    FrameParser,
    calculate_error,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="实时测试红外巡线偏差计算")
    parser.add_argument("--port", required=True, help="红外模块串口，例如 COM8")
    parser.add_argument("--baud", type=int, default=BAUDRATE, help="串口波特率")
    args = parser.parse_args()

    try:
        import serial
    except ImportError:
        parser.error("缺少 pyserial，请运行: pip install pyserial")

    frame_parser = FrameParser()
    with serial.Serial(args.port, args.baud, timeout=0.05, write_timeout=0.5) as port:
        try:
            port.write(ENABLE_DIGITAL_COMMAND)
            port.flush()
            print("读取中，按 Ctrl+C 退出。")
            while True:
                data = port.read(port.in_waiting or 1)
                for digital in frame_parser.parse_values(data):
                    error_cm = calculate_error(digital)
                    print(f"digital={digital} -> calculate_error={error_cm!r} cm")
        except KeyboardInterrupt:
            print("\n测试结束。")
        finally:
            port.write(DISABLE_OUTPUT_COMMAND)
            port.flush()


if __name__ == "__main__":
    main()