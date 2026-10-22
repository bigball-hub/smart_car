"""根据八路红外数字量计算巡线转向角速度。"""
import time


class PIDController:
    def __init__(self, kp=1.0, ki=0.0, kd=0.0,
                 output_min=-1.0, output_max=1.0,
                 integral_limit=5.0, max_angular_radps=100.0):
        self.kp = float(kp)  # 比例增益
        self.ki = float(ki)  # 积分增益
        self.kd = float(kd)  # 微分增益
        self.output_min = float(output_min)  # PID 归一化输出下限
        self.output_max = float(output_max)  # PID 归一化输出上限
        self.integral_limit = abs(float(integral_limit))  # 积分限幅
        self.max_angular_radps = abs(float(max_angular_radps))  # 最大转向角速度，rad/s
        self.integral = 0.0  # 误差积分
        self.previous_error = None  # 上一次归一化误差
        self.previous_time = None  # 上一次计算时刻
        self.line_error_cm = 0.0  # 黑线相对探头阵列中心的偏差，cm

    def update_line_error(self, digital):
        """从 x1 到 x8 的数字量更新黑线偏差；全白时保留上次有效值。"""
        from IR_line_track import calculate_error  # 延迟导入红外偏差函数
        error_cm = calculate_error(digital)  # 计算黑线相对阵列中心的偏差
        if error_cm is not None:  # 检测到黑线时更新
            self.line_error_cm = error_cm  # 保存偏差，单位厘米
        return self.line_error_cm  # 返回当前偏差

    def reset(self):
        """清空积分和微分历史。"""
        self.integral = 0.0
        self.previous_error = None
        self.previous_time = None

    def update(self, dt=None):
        """计算转向角速度；偏差为正时输出负 w，使车辆向右转。"""
        now = time.monotonic()  # 读取单调时钟
        if dt is None:
            dt = 0.0 if self.previous_time is None else now - self.previous_time
        self.previous_time = now  # 保存本次时刻
        dt = max(float(dt), 1e-4)  # 避免除以零

        error = self.line_error_cm / 3.5  # 按传感器最大偏移量归一化到约 [-1, 1]
        self.integral += error * dt  # 累积误差
        self.integral = max(-self.integral_limit, min(self.integral_limit, self.integral))  # 限制积分
        derivative = 0.0 if self.previous_error is None else (error - self.previous_error) / dt  # 误差变化率
        self.previous_error = error  # 保存误差供下次微分计算

        pid_output = self.kp * error + self.ki * self.integral + self.kd * derivative  # 计算 PID 输出
        pid_output = max(self.output_min, min(self.output_max, pid_output))  # 限制归一化 PID 输出
        angular_z_radps = -pid_output * self.max_angular_radps  # 反转方向并换算为角速度
        return max(-self.max_angular_radps, min(self.max_angular_radps, angular_z_radps))  # 限制角速度