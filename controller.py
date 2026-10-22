"""红外优先、视觉备用的巡线控制器。"""  # 说明本程序用途
import argparse  # 解析命令行中的串口和摄像头参数
import time  # 获取循环时间并控制运行周期

import cv2  # 读取摄像头图像并处理键盘退出
import serial  # 打开电机和红外模块串口

import vision_line_track as vision  # 导入视觉巡线算法与参数
from calculator import PIDController as IRPIDController  # 导入红外巡线 PID 控制器
from receiver import IRFrameParser, read_ir_digital  # 导入红外帧解析器和接收函数
from sender import send_command  # 导入 STM32 控制帧发送函数
from IR_line_track import ENABLE_DIGITAL_COMMAND, DISABLE_OUTPUT_COMMAND  # 导入红外模块启停命令


# 按实际接线修改串口和摄像头编号。
MOTOR_PORT = "COM9"  # STM32 电机控制串口
IR_PORT = "COM8"  # 红外模块串口
BAUD_RATE = 115200  # 两个串口使用的波特率
CAMERA_ID = vision.CAMERA_ID  # 默认沿用视觉模块设置的摄像头编号

FORWARD_SPEED_MPS = 0.2  # 固定前进线速度，单位 m/s
MAX_ANGULAR_RADPS = 0.4  # 转向角速度绝对值上限，单位 rad/s
CONTROL_PERIOD_S = 0.05  # 控制循环目标周期，单位秒

# 红外巡线 PID 参数。
IR_KP, IR_KI, IR_KD = 0.5, 0.0, 0.5  # 红外 PID 的比例、积分和微分系数


def main() -> None:  # 定义主程序入口
    parser = argparse.ArgumentParser(description="红外优先、视觉备用的巡线控制器")  # 创建命令行参数解析器
    parser.add_argument("--motor-port", default=MOTOR_PORT, help="STM32 控制串口")  # 添加电机串口参数
    parser.add_argument("--ir-port", default=IR_PORT, help="红外模块串口")  # 添加红外串口参数
    parser.add_argument("--camera", type=int, default=CAMERA_ID, help="摄像头编号")  # 添加摄像头编号参数
    args = parser.parse_args()  # 读取用户传入的命令行参数

    ir_pid = IRPIDController(  # 创建红外巡线 PID 控制器
        kp=IR_KP,  # 设置红外 PID 比例系数
        ki=IR_KI,  # 设置红外 PID 积分系数
        kd=IR_KD,  # 设置红外 PID 微分系数
        max_angular_radps=MAX_ANGULAR_RADPS,  # 设置红外控制的最大角速度
    )  # 完成红外 PID 初始化
    vision_pid = vision.PIDController(  # 创建视觉模块提供的 PID 控制器
        vision.KP, vision.KI, vision.KD, vision.MAX_STEER  # 使用视觉模块配置的参数和转向限幅
    )  # 完成视觉 PID 初始化
    ir_parser = IRFrameParser()  # 创建红外数据帧解析器并保留跨读取缓存
    last_vision_time = time.monotonic()  # 记录视觉 PID 的初始更新时间

    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)  # 使用 DirectShow 打开指定摄像头
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 请求摄像头使用 MJPG 格式
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, vision.CAMERA_WIDTH)  # 设置摄像头图像宽度
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, vision.CAMERA_HEIGHT)  # 设置摄像头图像高度
    if not camera.isOpened():  # 检查摄像头是否成功打开
        raise RuntimeError(f"无法打开摄像头 {args.camera}")  # 打不开时报告错误并停止程序

    try:  # 确保退出时释放摄像头资源
        # 电机串口和红外模块串口分别打开。
        with serial.Serial(args.motor_port, BAUD_RATE, timeout=0.02, write_timeout=0.2) as motor, \
                serial.Serial(args.ir_port, BAUD_RATE, timeout=0.02) as ir:  # 打开两个独立串口
            ir.write(ENABLE_DIGITAL_COMMAND)  # 请求红外模块开始输出数字量
            ir.flush()  # 确保启动命令发送完成
            print(f"电机串口：{args.motor_port}；红外串口：{args.ir_port}；摄像头：{args.camera}")  # 显示当前设备配置
            print("红外有效时优先使用红外；红外无有效结果时改用视觉。按 q 或 Ctrl+C 停车退出。")  # 显示切换策略和退出方式

            try:  # 捕获键盘中断并在退出时停车
                while True:  # 持续读取传感器并生成控制命令
                    loop_start = time.monotonic()  # 记录本轮开始时间
                    digital = read_ir_digital(ir, ir_parser)  # 从接收器读取最新八路红外数字量
                    ir_valid = digital is not None and any(value == 0 for value in digital)  # 至少一路检测到黑线才视为红外有效

                    if ir_valid:  # 红外有效时优先采用红外结果
                        # 红外检测到黑线：用红外 PID 直接计算角速度。
                        error_cm = ir_pid.update_line_error(digital)  # 计算并保存红外黑线偏差，单位厘米
                        angular_z_radps = ir_pid.update()  # 根据红外偏差计算转向角速度
                        vision_pid.reset()  # 切回红外时清除视觉 PID 历史
                        last_vision_time = time.monotonic()  # 重置视觉 PID 的计时起点
                        mode = f"IR e={error_cm:+.2f}cm"  # 记录当前使用红外的状态文本
                    else:  # 红外没有有效黑线结果时使用视觉备用
                        # 红外本轮没有有效黑线结果，读取图像作为备用。
                        ret, frame = camera.read()  # 从摄像头读取一帧图像
                        if ret:  # 成功读取图像时继续视觉检测
                            left = vision.get_left_image(frame)  # 从摄像头图像提取左目图像
                            result, debug, binary = vision.detect_line(left)  # 检测轨迹并获得误差等结果
                        else:  # 摄像头本轮读取失败时视为没有视觉结果
                            result = None  # 设置无轨迹结果，后续进入停车分支

                        if result is not None:  # 视觉检测到有效轨迹
                            now = time.monotonic()  # 获取当前时刻以计算视觉 PID 时间间隔
                            dt = max(now - last_vision_time, 1e-3)  # 计算帧间隔并避免零时间间隔
                            last_vision_time = now  # 保存本次视觉 PID 更新时间
                            steer = vision_pid.update(result["error"], dt)  # 根据视觉误差计算转向量
                            steer *= vision.STEER_SIGN  # 应用视觉模块配置的转向方向修正
                            steer = max(-vision.MAX_STEER, min(vision.MAX_STEER, steer))  # 将视觉转向量限制在允许范围
                            angular_z_radps = vision.steer_to_angular_velocity(  # 将视觉转向量换算为角速度
                                steer, MAX_ANGULAR_RADPS  # 传入转向量和角速度上限
                            )  # 得到 STM32 使用的 w，单位 rad/s
                            ir_pid.reset()  # 切换到视觉时清除红外 PID 历史
                            mode = f"Vision e={result['error']:+.2f} steer={steer:+.0f}"  # 记录视觉误差和转向量
                        else:  # 红外和视觉都没有检测到有效路线
                            angular_z_radps = 0.0  # 将转向角速度设为零
                            ir_pid.reset()  # 清除红外 PID 历史，避免恢复时突变
                            vision_pid.reset()  # 清除视觉 PID 历史，避免恢复时突变
                            mode = "Line lost"  # 标记当前为丢线状态

                    if mode == "Line lost":  # 两种传感器都丢线时停车
                        linear_x_mps = 0.0  # 将前进速度设为零
                    else:  # 任一传感器识别到路线时继续巡线
                        linear_x_mps = FORWARD_SPEED_MPS  # 使用配置的固定前进速度

                    send_command(  # 打包并发送本轮运动命令给 STM32
                        motor,  # 使用 STM32 电机控制串口
                        linear_x_mps=linear_x_mps,  # 发送前进线速度 v
                        angular_z_radps=angular_z_radps,  # 发送转向角速度 w
                    )  # 完成本轮控制命令发送
                    print(  # 打印控制来源和发送速度便于观察
                        f"mode={mode}, v={linear_x_mps:.2f} m/s, "  # 显示模式及线速度
                        f"w={angular_z_radps:+.3f} rad/s"  # 显示角速度
                    )  # 完成状态输出

                    elapsed = time.monotonic() - loop_start  # 计算本轮已用时间
                    time.sleep(max(0.0, CONTROL_PERIOD_S - elapsed))  # 若本轮较快则等待至目标周期

                    key = cv2.waitKey(1) & 0xFF  # 检查是否有键盘按键输入
                    if key == ord("q") or key == 27:  # 按 q 或 Esc 时请求退出
                        break  # 离开控制循环
            except KeyboardInterrupt:  # 捕获用户按下 Ctrl+C
                print("\n收到 Ctrl+C，正在停车。")  # 提示正在执行退出停车
            finally:  # 正常退出或中断时都执行停车和设备清理
                send_command(motor, linear_x_mps=0.0, angular_z_radps=0.0)  # 向 STM32 发送零速度停车帧
                ir.write(DISABLE_OUTPUT_COMMAND)  # 命令红外模块停止数字量输出
                ir.flush()  # 确保停止输出命令发送完成
    finally:  # 即使串口打开或控制过程异常也释放摄像头
        camera.release()  # 关闭摄像头并释放资源
        cv2.destroyAllWindows()  # 关闭 OpenCV 创建的窗口


if __name__ == "__main__":  # 判断脚本是否被直接运行
    main()  # 启动巡线控制主程序