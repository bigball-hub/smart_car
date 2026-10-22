"""读取并逐行输出八路红外传感器的数字量。"""  # 说明脚本用途
import argparse  # 解析命令行参数
import re  # 匹配串口协议帧和传感器数值
import time  # 控制传感器预热等待时间

BAUDRATE = 115200  # 默认串口波特率
ENABLE_DIGITAL_COMMAND = b"$0,0,1#"  # 命令模块仅输出数字量
DISABLE_OUTPUT_COMMAND = b"$0,0,0#"  # 命令模块停止输出
FRAME_RE = re.compile(r"^\$D,(.*)#$")  # 匹配数字量数据帧
VALUE_RE = re.compile(r"x([1-8]):([01])")  # 提取 x1 到 x8 的 0/1 数值
SENSOR_POSITIONS_CM = (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5)  # 各探头相对阵列中心的位置


def calculate_error(digital: list[int]) -> float | None:  # 根据八路数字量计算黑线偏差
    """返回黑线中心相对探头阵列中心的误差，单位为厘米；未检测到黑线时返回 None。"""
    if len(digital) != 8 or any(value not in (0, 1) for value in digital):  # 验证输入为八路 0/1
        raise ValueError("digital 必须是包含 8 个 0/1 值的序列")  # 拒绝无效输入
    black_positions = [position for position, value in zip(SENSOR_POSITIONS_CM, digital) if value == 0]  # 收集检测到黑线的探头位置
    if not black_positions:  # 所有探头都检测到白底
        return None  # 没有黑线位置可用于计算
    return sum(black_positions) / len(black_positions)  # 求黑线覆盖探头位置的平均值


def parse_frame(frame: str) -> list[int]:  # 解析一帧数字量数据
    match = FRAME_RE.fullmatch(frame.strip())  # 去除空白并检查帧格式
    if not match:  # 如果帧不是数字量格式
        raise ValueError("不是数字量数据帧")  # 报告帧格式错误
    values = {int(index): int(value)  # 将传感器编号和值转为整数
              for index, value in VALUE_RE.findall(match.group(1))}  # 提取所有传感器数据
    if set(values) != set(range(1, 9)):  # 检查 x1 到 x8 是否齐全
        raise ValueError("数据帧必须包含 x1 到 x8")  # 缺少传感器值时报告错误
    return [values[i] for i in range(1, 9)]  # 按 x1 到 x8 顺序返回数值


class FrameParser:  # 从串口字节流中提取完整数据帧
    def __init__(self) -> None:  # 初始化帧解析器
        self.buffer = ""  # 保存尚未组成完整帧的数据

    def parse_values(self, data: bytes) -> list[list[int]]:  # 从字节块中提取数字量数组
        values = []  # 保存本次解析出的有效数字量帧
        for frame in self.feed(data):  # 逐一处理拼出的完整帧
            try:  # 忽略模拟帧和格式错误帧
                values.append(parse_frame(frame))  # 解析并保存八路数字量
            except ValueError:  # 当前帧不是有效数字量
                continue  # 继续检查后续帧
        return values  # 返回解析到的所有数字量数组

    def feed(self, data: bytes) -> list[str]:  # 输入新字节并返回完整帧
        self.buffer += data.decode("ascii", errors="ignore")  # 将字节追加为 ASCII 文本
        frames = []  # 保存本次提取到的完整帧
        while "$" in self.buffer and "#" in self.buffer:  # 缓冲区中存在帧首和帧尾
            start = self.buffer.find("$")  # 找到帧起始位置
            end = self.buffer.find("#", start)  # 找到帧结束位置
            if end < 0:  # 当前帧还没有接收完整
                self.buffer = self.buffer[start:]  # 保留未完成帧供下次拼接
                break  # 等待后续串口数据
            frames.append(self.buffer[start:end + 1])  # 保存一条完整数据帧
            self.buffer = self.buffer[end + 1:]  # 移除已处理的数据
        if "$" not in self.buffer:  # 缓冲区没有帧起始符
            self.buffer = ""  # 丢弃帧外的无效字符
        elif len(self.buffer) > 256:  # 防止异常数据让缓冲区持续增长
            self.buffer = self.buffer[-256:]  # 只保留末尾数据
        return frames  # 返回提取到的完整帧


def main() -> None:  # 程序入口
    parser = argparse.ArgumentParser(description="输出八路红外传感器数字量")  # 创建参数解析器
    parser.add_argument("--port", required=True, help="串口，例如 COM8")  # 设置必填串口参数
    parser.add_argument("--baud", type=int, default=BAUDRATE, help="波特率")  # 设置波特率参数
    parser.add_argument("--warmup", type=float, default=20.0, help="传感器预热秒数")  # 设置预热时间
    args = parser.parse_args()  # 读取命令行参数

    try:  # 尝试加载串口库
        import serial  # 导入 pyserial
    except ImportError:  # 系统未安装串口库
        parser.error("缺少 pyserial，请运行: pip install pyserial")  # 显示安装提示并退出

    port = serial.Serial(args.port, args.baud, timeout=0.05, write_timeout=0.5)  # 打开串口
    frames = FrameParser()  # 创建串口帧解析器
    try:  # 确保退出时会关闭模块和串口
        if args.warmup > 0:  # 预热时间大于零时
            time.sleep(args.warmup)  # 等待传感器稳定
        port.reset_input_buffer()  # 清除预热期间收到的旧数据
        port.write(ENABLE_DIGITAL_COMMAND)  # 请求模块仅输出数字量
        port.flush()  # 等待命令写入串口
        while True:  # 持续读取传感器数据
            data = port.read(port.in_waiting or 1)  # 读取已有数据或等待一个字节
            for frame in frames.feed(data):  # 逐帧处理收到的数据
                try:  # 尝试解析数字量数据帧
                    values = parse_frame(frame)  # 提取 x1 到 x8 的数字量
                except ValueError:  # 忽略格式错误或模拟量数据帧
                    continue  # 继续处理下一帧
                print(*values, sep=",")  # 每行输出八个逗号分隔的 0/1 值
    except KeyboardInterrupt:  # 用户按下 Ctrl+C
        pass  # 转入清理流程
    finally:  # 无论如何退出都清理串口
        try:  # 尝试通知模块停止发送
            port.write(DISABLE_OUTPUT_COMMAND)  # 发送停止输出命令
            port.flush()  # 确保停止命令已发出
        finally:  # 即使命令发送失败也释放资源
            port.close()  # 关闭串口


if __name__ == "__main__":  # 仅在直接运行脚本时启动
    main()  # 执行主程序
