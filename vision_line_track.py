import cv2
import math
import numpy as np
import time


# ============================================================
# 1. 基本配置
# ============================================================

# 摄像头编号
CAMERA_ID = 1

# ------------------------------------------------------------
# 双目摄像头是否输出：
#
# | LEFT | RIGHT |
#
# 如果你的摄像头是一张左右拼接图，设置 True
# 如果 /dev/video0 本身就是左摄像头，设置 False
# ------------------------------------------------------------
STEREO_SIDE_BY_SIDE = True


# 双目拼接图分辨率
# 例如左右各 640x480 -> 总输出 1280x480
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 480


# ------------------------------------------------------------
# ROI
#
# 只使用图像下方区域进行循迹
#
# 0.55 表示从图像高度 55% 的位置开始往下看
# ------------------------------------------------------------
ROI_TOP_RATIO = 0.55


# ------------------------------------------------------------
# 最小轨迹面积比例
#
# 太小的黑色区域认为是噪声
# ------------------------------------------------------------
MIN_AREA_RATIO = 0.0003


# ------------------------------------------------------------
# 最大轨迹面积比例
#
# 黑线面积占 ROI 比例超过该值时，视为视觉数据无效。
# 用于过滤大片黑色区域（阴影、桌面、出界、镜头被遮挡等）。
# 例如 0.5 表示黑色前景超过 ROI 一半即判为无效。
# 设为 >= 1.0 可关闭该过滤。
# ------------------------------------------------------------
MAX_AREA_RATIO = 0.2


# ------------------------------------------------------------
# 相机安装偏移
#
# 如果摄像头光轴没有正对小车中心，
# 可以通过这个值修正。
#
# 正数 = 目标中心向右移动
# 负数 = 向左
# ------------------------------------------------------------
CENTER_OFFSET_PX = 0
"car_center_x = (rw / 2+CENTER_OFFSET_PX)"


# ============================================================
# 2. PID 参数
# ============================================================

# 第一轮建议从比较小的参数开始
KP = 0.70
KI = 0.00
KD = 0.30

# 最大转向输出
# 最后控制量范围：
#
# -100 ~ +100
#
MAX_STEER = 100


def steer_to_angular_velocity(steer, max_angle_deg=60, linear_speed_mps=0.05):
    """把视觉归一化转向量 steer 换算为 STM32 使用的角速度 w（rad/s）。

    参数：
        steer            : 视觉转向量，范围约 -MAX_STEER ~ +MAX_STEER（正=向右）。
        max_angle_deg    : 最大前轮转角（度），steer 满量程时对应该角度。
        linear_speed_mps : 当前前进线速度（m/s），由控制器传入实际速度。

    换算思路：
        1) 把 steer 归一化到 [-1, 1]；
        2) 乘最大转角得到前轮转角（注意取负号以匹配 STM32 的 yaw 约定）；
        3) 用小车轴距/轮距把前轮转角换算成转弯半径；
        4) w = v / R。

    异常：
        steer 满量程使转角正好达到 60° 时抛 ValueError（边界保护）；
        转弯半径过小（接近运动学奇异点）时也抛 ValueError。
    """
    # 小车几何参数：轴距（前后轮距）与轮距（左右轮距），单位 m
    wheel_base_m = 0.144
    track_width_m = 0.162

    # 把 steer 归一化到 [-1, 1]，防止超范围输入
    steer_ratio = float(np.clip(steer / MAX_STEER, -1.0, 1.0))
    # 视觉 steer 为正表示向右，取负号后与 STM32 的 yaw 约定对齐
    angle_deg = -steer_ratio * abs(float(max_angle_deg))
    # 边界保护：转角必须严格小于 60°，否则视为非法转向
    if abs(angle_deg) >= 60:
        raise ValueError("steering angle must be between -60 and +60 degrees")

    # 角度转弧度
    angle_rad = math.radians(angle_deg)
    # 转角接近 0（直行）时角速度为 0，直接返回避免除零
    if abs(angle_rad) < 1e-9:
        return 0.0

    # 由前轮转角推算转弯半径：R = 轴距 / tan(转角) - 轮距/2
    # 与 function_test/stm32_servo_angle_test.py 使用同一公式，保持一致性
    radius_m = wheel_base_m / math.tan(angle_rad) - track_width_m / 2.0
    # 半径过小接近运动学奇异点（几乎原地转），无法换算，抛异常
    if abs(radius_m) < 1e-4:
        raise ValueError("steering angle is too close to the kinematic singularity")
    # 角速度 w = 线速度 / 半径
    return float(linear_speed_mps) / radius_m
# ============================================================
# 3. 速度配置
# ============================================================

# 直线基础速度
BASE_SPEED = 40

# 最低循迹速度
MIN_SPEED = 20

# 最大速度
MAX_SPEED = 50


# ============================================================
# 4. 转向方向
# ============================================================
#
# 程序规定：
#
# steer > 0  -> 向右
# steer < 0  -> 向左
#
# 如果实际车辆方向相反：
#
# STEER_SIGN = -1
#
STEER_SIGN = 1


# ============================================================
# PID 控制器
# ============================================================

class PIDController:
    """离散 PID 控制器，把轨迹误差转换成视觉转向量 steer。

    输出单位与输入同为归一化量：内部先算无量纲 PID，再乘以 output_limit
    (即 MAX_STEER) 放大到 [-MAX_STEER, MAX_STEER]。
    """

    def __init__(
        self,
        kp,
        ki,
        kd,
        output_limit=100
    ):
        # 比例、积分、微分系数
        self.kp = kp
        self.ki = ki
        self.kd = kd

        # 输出限幅（同时也是把无量纲 PID 放大到 steer 的系数）
        self.output_limit = output_limit

        # 积分累计值
        self.integral = 0.0
        # 上一次的误差（用于计算微分）
        self.last_error = 0.0

        # 微分项低通滤波后的历史值
        self.last_derivative = 0.0

        # 是否为首帧（首帧微分强制为 0，避免启动瞬间冲击）
        self.first = True


    def reset(self):
        """清空控制器历史状态，切换到其他传感器或丢线恢复时调用。"""
        self.integral = 0.0
        self.last_error = 0.0
        self.last_derivative = 0.0
        self.first = True


    def update(self, error, dt):
        """输入当前误差 error 和时间间隔 dt，返回限幅后的转向量 steer。"""

        # 防止 dt 为 0 或负导致除零 / 异常
        if dt <= 0:
            dt = 1e-3


        # ----------------------------------------------------
        # P项（当前误差）
        # ----------------------------------------------------

        p = error


        # ----------------------------------------------------
        # I项（误差随时间的累积）
        # ----------------------------------------------------

        self.integral += error * dt

        # 积分限幅，防止积分饱和（windup）
        self.integral = np.clip(
            self.integral,
            -5.0,
            5.0
        )


        # ----------------------------------------------------
        # D项（误差变化率，预判趋势）
        # ----------------------------------------------------

        if self.first:
            # 首帧没有上一误差，微分设为 0
            derivative = 0.0
            self.first = False

        else:
            # 误差变化率 = (本次误差 - 上次误差) / 时间
            derivative = (
                error - self.last_error
            ) / dt


        # 对微分项做一阶低通滤波，抑制噪声导致的抖动
        alpha = 0.3

        derivative = (alpha * self.last_derivative+(1 - alpha) * derivative)

        # 保存滤波后的微分与本次误差，供下次使用
        self.last_derivative = derivative
        self.last_error = error


        # ----------------------------------------------------
        # 归一化 PID 输出
        # ----------------------------------------------------

        output = (
            self.kp * p
            +
            self.ki * self.integral
            +
            self.kd * derivative
        )


        # 放大到 steer 量程
        output *= self.output_limit


        # 输出限幅到 [-output_limit, output_limit]
        output = np.clip(
            output,
            -self.output_limit,
            self.output_limit
        )


        return output


# ============================================================
# 轨迹检测
# ============================================================

def detect_line(frame):
    """对单目（左目）图像做一次黑线检测，返回误差、调试图与二值图。

    输入：
        frame : BGR 彩色图像（左目或右目画面）。

    输出（三元组）：
        result : 检测成功时返回字典，含 error / lateral_error / heading_error /
                 confidence / target_x / area；失败时返回 None。
        debug  : 在原图上叠加 ROI 线、扫描点、目标点等信息的调试图。
        binary : ROI 的二值化结果（黑线为白前景）。

    error 归一化到约 [-1.2, 1.2]：
        error > 0 表示轨迹中心偏图像右侧（需要向右修正），
        error < 0 表示偏左。
    """

    h, w = frame.shape[:2]#(H,W,Channel)只取前两个(H,W)
    #frame为BGR图像，h为高度，w为宽度

    # ========================================================
    # 1. 取 ROI
    #
    # 只截取图像下方区域，减少远处干扰和计算量
    # ========================================================

    roi_y0 = int(
        h * ROI_TOP_RATIO
    )

    roi = frame[
        roi_y0:h,
        :
    ].copy()#取了图片下半部分作为ROI，删去的上半部分比例为ROI_TOP_RATIO

    # ROI 的高度和宽度
    rh, rw = roi.shape[:2]#(H,W,Channel)只取前两个(H,W)


    # ========================================================
    # 2. 灰度
    # ========================================================

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )#灰度化


    # ========================================================
    # 3. 高斯滤波
    # ========================================================

    gray = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )#核大小为5x5，自动计算标准差


    # ========================================================
    # 4. OTSU 自动阈值
    #
    # 黑色轨迹：
    #
    # THRESH_BINARY_INV
    #
    # 会让：
    #
    # 黑线 -> 白
    # 背景 -> 黑
    # ========================================================

    threshold_value, binary = cv2.threshold(

        gray,

        0,
        255,

        cv2.THRESH_BINARY_INV
        +
        cv2.THRESH_OTSU
    )#实现二值化
    "OTSU自动阈值分割, cv2.THRESH_BINARY_INV反向黑色轨迹前景->白, 背景->黑"

    # ========================================================
    # 5. 形态学去噪
    # ========================================================

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5)
    )#结构元素的形状为矩形，即一个 5*5 全为 1 的矩阵
    #结构元素的大小（尺寸）。尺寸越大，滤波/抹除和填补的能力越强

    # 去除小噪声
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )
    #先腐蚀（Erosion） 后膨胀（Dilation），执行一次开运算

    # 填补轨迹中的小孔
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )#先膨胀（Dilation） 后腐蚀（Erosion），执行一次闭运算


    # ========================================================
    # 6. 找轮廓
    # ========================================================

    contours, _ = cv2.findContours(

        binary,

        cv2.RETR_EXTERNAL,

        cv2.CHAIN_APPROX_SIMPLE
    )#contours是一个list，里面每个元素都是一个轮廓的点集，_是层级信息,忽略
    #表示仅检测最外围的轮廓（External Contour），忽略所有嵌套在内部的孔洞或子轮廓
    #轮廓近似方法（Contour Approximation Method），删除冗余的直线像素点，仅保留关键拐点。

    debug = frame.copy()


    # ROI 起点
    cv2.line(
        debug,
        (0, roi_y0),
        (w - 1, roi_y0),
        (255, 255, 0),
        2
    )#在原始图片上画线；线条颜色(B,G,R);线条宽度


    if len(contours) == 0:

        return None, debug, binary


    # ========================================================
    # 7. 找面积最大的区域
    # ========================================================

    contour = max(
        contours,
        key=cv2.contourArea
    )#以面积大小作为比较标准，最终返回面积最大的那个轮廓

    area = cv2.contourArea(
        contour
    )#最大面积


    roi_area = rw * rh


    if area < roi_area * MIN_AREA_RATIO:

        return None, debug, binary#如果检测到的线的面积低于roi区域的阈值比例


    # 面积过大：视为视觉数据无效（阴影 / 大片黑色 / 镜头遮挡等）
    if area > roi_area * MAX_AREA_RATIO:

        # 在调试图上标注，便于现场调试观察
        cv2.putText(
            debug,
            f"AREA TOO LARGE ({area / roi_area:.2f})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )
        return None, debug, binary


    # ========================================================
    # 8. 只保留轨迹轮廓
    # ========================================================

    mask = np.zeros(
        (rh, rw),
        dtype=np.uint8
    )#创建与roi区域大小相同的全黑的单通道图像

    cv2.drawContours(
        mask,
        [contour],
        -1,
        255,
        thickness=-1
    )#在黑色mask上绘制出白色目标区域；thickness=-1，实心填充；-1绘制所有轮廓


    # ========================================================
    # 9. 三条扫描线
    #
    # far  : 较远（ROI 高度 25% 处）
    # mid  : 中间（55% 处）
    # near : 最近（82% 处）
    #
    # 在不同高度各取一条水平带，得到轨迹的多个横坐标，
    # 比只用单一质心更稳定，也能估计弯道方向。
    # ========================================================

    scan_positions = {

        "far": 0.25,

        "mid": 0.55,

        "near": 0.82
    }#几条不同位置线的比例

    # 保存每条扫描带的有效中心点 {名称: (x, y)}
    centers = {}

    # 扫描带的半高度（像素），至少 4 像素，避免太薄的带取不到点
    band_half_height = max(
        4,
        int(rh * 0.025)
    )#定义了一个带状区域半高度


    for name, ratio in scan_positions.items():

        # 该扫描带的中心 y 坐标（ROI 坐标）
        y = int(
            rh * ratio
        )

        # 带状区域的上下边界（裁剪到 ROI 内）
        y1 = max(
            0,
            y - band_half_height
        )

        y2 = min(
            rh,
            y + band_half_height
        )#y1,y2定义了一个带状区域


        band = mask[
            y1:y2,
            :
        ]#band即为这个带状区域


        # 找出带内所有白色（黑线）像素坐标
        ys, xs = np.where(
            band > 0
        )#寻找所有白色目标点的坐标


        # 白点足够多才认为这条带有可靠黑线
        if len(xs) > 20:

            # 取 x 坐标中位数作为该带的轨迹横坐标，比均值更抗噪声
            cx = int(
                np.median(xs)
            )

            # 记录该带的中心点（x 用中位数，y 用带中心）
            centers[name] = (
                cx,
                y
            )#定义了画面中点


    # 至少需要两个有效扫描点才能估计轨迹，否则认为没检测到
    if len(centers) < 2:

        return None, debug, binary


    # ========================================================
    # 10. 计算轨迹目标中心
    #
    # 越靠近车的点权重越高
    # ========================================================

    weights = {

        "far": 0.50,

        "mid": 0.70,

        "near": 0.50
    }#可调节超参数


    weighted_x = 0.0#用于储存三个位置x的加权值
    weight_sum = 0.0#用于储存归一化权重


    for name, point in centers.items():

        weight = weights[name]

        weighted_x += (
            point[0] * weight
        )

        weight_sum += weight


    target_x = (
        weighted_x
        /
        weight_sum
    )#归一化后的位置


    # ========================================================
    # 11. 小车目标中心
    # ========================================================

    car_center_x = (
        rw*0.5
        +
        CENTER_OFFSET_PX
    )


    # ========================================================
    # 12. 横向误差
    #
    # 标准化为大约 [-1, 1]
    # ========================================================

    lateral_error = (

        target_x
        -
        car_center_x

    ) / (

        rw / 2
    )


    # ========================================================
    # 13. 航向误差
    #
    # 根据远处点与近处点的位置关系判断：
    #
    # 路线是向左弯还是向右弯
    # ========================================================

    heading_error = 0.0


    if (
        "far" in centers
        and
        "near" in centers
    ):

        far_x = centers["far"][0]

        near_x = centers["near"][0]


        heading_error = (

            far_x
            -
            near_x

        ) / (

            rw / 2
        )


    # ========================================================
    # 14. 综合误差
    #
    # 横向位置更重要：
    #
    # 75% 横向
    # 25% 方向
    # ========================================================

    error = (

        0.75 * lateral_error
        +
        0.25 * heading_error
    )


    error = float(
        np.clip(
            error,
            -1.2,
            1.2
        )
    )#限制数值大小


    # ========================================================
    # 15. 置信度
    # ========================================================

    area_confidence = min(

        1.0,

        area / (
            roi_area * 0.10
        )
    )


    point_confidence = (
        len(centers)
        /
        3.0
    )


    confidence = (

        0.5 * area_confidence
        +
        0.5 * point_confidence
    )


    # ========================================================
    # 16. 可视化
    # ========================================================

    # ROI 中轨迹轮廓
    contour_global = (
        contour
        +
        np.array(
            [[[0, roi_y0]]]
        )
    )#contour数组形状(N, 1, 2)，N是轮廓上边界点的个数；2是(x,y)点；1是固定维度
    #相当于从roi中恢复到原图坐标

    cv2.drawContours(
        debug,
        [contour_global],
        -1,
        (0, 255, 0),
        2
    )#画出目标


    # 小车中心线
    center_x_int = int(
        car_center_x
    )


    cv2.line(
        debug,
        (
            center_x_int,
            roi_y0
        ),
        (
            center_x_int,
            h - 1
        ),
        (255, 0, 0),
        2
    )#在roi区域画上一条相机中心竖线

    

    # 各扫描点
    colors = {

        "far": (255, 0, 255),

        "mid": (0, 255, 255),

        "near": (0, 0, 255)
    }

    for name, (cx, cy) in centers.items():
        global_y = cy + roi_y0  # ROI 坐标转换为原图坐标

    # 绘制该扫描点所在的水平线
        cv2.line(
            debug,
            (0, global_y),
            (w - 1, global_y),
            colors[name],
            1
        )

    for name, (cx, cy) in centers.items():

        global_y = (
            cy
            +
            roi_y0
        )#在原图中恢复坐标


        cv2.circle(
            debug,
            (
                cx,
                global_y
            ),
            8,
            colors[name],
            -1
        )


    # 综合目标点
    target_y = int(
        roi_y0
        +
        rh * 0.75
    )#纵坐标只是固定画在检测区域的 75% 处


    cv2.circle(
        debug,
        (
            int(target_x),#target_x是加权生成的
            target_y
        ),
        10,
        (0, 165, 255),
        -1
    )


    # 中心 -> 目标
    cv2.line(
        debug,
        (
            center_x_int,
            target_y
        ),
        (
            int(target_x),
            target_y
        ),
        (255, 255, 255),
        3
    )


    cv2.putText(

        debug,

        f"error: {error:+.3f}",

        (20, 40),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.8,

        (0, 255, 0),

        2
    )#显示文字的代码


    cv2.putText(

        debug,

        f"lateral: {lateral_error:+.3f}",

        (20, 75),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.7,

        (0, 255, 255),

        2
    )


    cv2.putText(

        debug,

        f"heading: {heading_error:+.3f}",

        (20, 110),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.7,

        (255, 0, 255),

        2
    )


    cv2.putText(

        debug,

        f"confidence: {confidence:.2f}",

        (20, 145),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.7,

        (255, 255, 0),

        2
    )


    result = {

        "error": error,

        "lateral_error": lateral_error,

        "heading_error": heading_error,

        "confidence": confidence,

        "target_x": target_x,

        "area": area
    }


    return result, debug, binary


# ============================================================
# 根据弯道程度控制速度
# ============================================================

def calculate_speed(error, confidence):
    """根据误差大小和置信度给出速度建议（模块内部整数速度量，非 m/s）。

    - 直线（误差小）时更快，转弯（误差大）时更慢；
    - 置信度低时进一步降速，避免在不可靠检测下高速行驶。
    """
    # 误差绝对值，限制到 1 以内
    abs_error = min(
        abs(error),
        1.0
    )


    # 最大减速比例（误差为 1 时最多降速 55%）
    reduction = (
        0.55
        *
        abs_error
    )


    # 基础速度按误差衰减
    speed = (
        BASE_SPEED
        *
        (1.0 - reduction)
    )


    # 置信度较低时主动降速到 70%
    if confidence < 0.5:

        speed *= 0.7


    # 限制到 [MIN_SPEED, MAX_SPEED]
    speed = np.clip(

        speed,

        MIN_SPEED,

        MAX_SPEED
    )


    return int(speed)


# ============================================================
# 丢线转圈搜索配置（丢线前若干控制帧投票决定方向）
# ============================================================
#
# 当左右双目都丢线时，采用"转圈搜索"策略：
#   保持上一次前进线速度，并以最大转向角转圈，直到重新检测到轨迹；
#   不会因为丢线而停车。转圈方向由"丢线前若干控制帧投票"决定。
#
# INERTIA_ENABLE            : 是否启用丢线搜索（True 时丢线不停车，转圈找线）
# INERTIA_SEARCH_SPEED_MPS  : 丢线搜索时若从未记录到线速度，使用的最小搜索速度（m/s）
# INERTIA_DIR_VOTE_FRAMES   : 参与加权投票的最近控制帧数量
# INERTIA_MIN_STEER         : |steer| 小于该值的帧视为"弃权票"（方向不明确）
# INERTIA_SEARCH_DIR        : 加权求和为 0（平票/全弃权）时的默认方向（+1 右 / -1 左）
#
# 投票规则：越近的帧权重越大（窗口内第 i 帧权重 = i+1），
#   每帧贡献 符号(+1/-1) * 权重，累加后 >0 向右、<0 向左、==0 用默认方向。
#
INERTIA_ENABLE = True
INERTIA_SEARCH_SPEED_MPS = 0.05
INERTIA_DIR_VOTE_FRAMES = 5
INERTIA_MIN_STEER = 5
INERTIA_SEARCH_DIR = 1


class InertiaGate(object):
    """记录最近若干控制帧的转向方向并投票，用于丢线后转圈搜索。

    丢线时保持前进线速度 + 以接近最大的转向角转圈，
    转圈方向由丢线前 INERTIA_DIR_VOTE_FRAMES 帧的转向符号投票决定；
    不会因为丢线而停车。
    """

    def __init__(self):
        # 最近一次前进线速度，单位 m/s
        self.linear_speed = 0.0
        # 连续丢线帧计数（仅用于观测，不再用于停车）
        self.lost_frames = 0
        # 最近若干帧的转向投票队列，元素为 +1 / -1 / 0(弃权)
        self.votes = []

    def update(self, steer, linear_speed=0.0):
        """检测到线时调用：记录前进速度，并把本帧转向符号加入投票队列。"""
        self.lost_frames = 0
        self.linear_speed = float(linear_speed)
        steer = float(steer)
        if steer >= INERTIA_MIN_STEER:
            vote = 1
        elif steer <= -INERTIA_MIN_STEER:
            vote = -1
        else:
            vote = 0  # 方向不明确，弃权
        self.votes.append(vote)
        if len(self.votes) > INERTIA_DIR_VOTE_FRAMES:
            self.votes.pop(0)

    def tick_lost(self):
        """丢线时调用：累计丢线帧数。启用搜索时始终返回 True（不停车）。"""
        self.lost_frames += 1
        return bool(INERTIA_ENABLE)

    def vote_direction(self):
        """按最近多帧的转向符号投票，返回搜索方向（+1 右 / -1 左）。"""
        total = 0.0  # 保存所有历史方向票数的加权总和
        for i, vote in enumerate(self.votes):  # 按从旧到新的顺序遍历投票记录
            weight = (i + 1) ** 2  # 第 i 帧权重为平方值，越新的帧权重越大
            total += vote * weight  # 将方向符号乘以权重后累加

        if total > 0:  # 加权结果为正，最近总体趋势向右
            return 1  # 返回向右搜索
        if total < 0:  # 加权结果为负，最近总体趋势向左
            return -1  # 返回向左搜索
        return INERTIA_SEARCH_DIR  # 票数相抵或无有效票时使用配置的默认方向

    def inertia_steer(self):
        """丢线搜索转向量：按投票方向输出接近最大的转向角。

        使用 0.98*MAX_STEER 而非满量程，避免 steer_to_angular_velocity() 中
        angle_deg 正好落在 60° 硬边界（>=60 会抛 ValueError 导致停车）。
        """
        return float(self.vote_direction()) * MAX_STEER * 0.98

    def inertia_speed(self):
        """丢线搜索前进线速度：沿用上一次前进线速度；若从未记录到，用最小搜索速度。"""
        if self.linear_speed and self.linear_speed > 0.0:
            return self.linear_speed
        return INERTIA_SEARCH_SPEED_MPS

    def reset(self):
        self.linear_speed = 0.0
        self.lost_frames = 0
        self.votes = []


# ============================================================
# 双目备用：右目检测误差符号修正
# ============================================================
# 如果你的相机把右目做了水平镜像输出，偏差方向会反，
# 此时把 RIGHT_ERROR_SIGN 设为 -1 即可。
RIGHT_ERROR_SIGN = 1


# ============================================================
# 获取左目
# ============================================================

def get_left_image(frame):
    """从整帧图像中取出左目画面。

    - 单目模式（STEREO_SIDE_BY_SIDE=False）：整帧就是左目，直接返回。
    - 左右拼接双目：取左半边作为左目。
    """
    if not STEREO_SIDE_BY_SIDE:

        return frame


    h, w = frame.shape[:2]

    # 拼接图宽度的一半
    half = (
        w // 2
    )


    # 默认：
    #
    # 左半边 = 左摄像头
    #
    left = frame[
        :,
        :half
    ]


    return left


# ============================================================
# 获取右目
# ============================================================

def get_right_image(frame):
    """从整帧图像中取出右目画面。

    - 单目模式：没有右目，返回 None。
    - 左右拼接双目：取右半边作为右目。
    """
    # 单目相机没有右目，返回 None 表示不可用
    if not STEREO_SIDE_BY_SIDE:

        return None


    h, w = frame.shape[:2]

    # 拼接图宽度的一半
    half = (
        w // 2
    )


    # 右半边 = 右摄像头
    right = frame[
        :,
        half:
    ]


    return right


# ============================================================
# 左目优先、右目兜底的轨迹检测
# ============================================================

def detect_best_line(frame, gate=None):
    """左目优先、右目兜底的轨迹检测。

    检测流程：
        1) 先用左目检测；左目成功则直接返回。
        2) 左目丢线时改用右目检测；右目成功则按 RIGHT_ERROR_SIGN 修正误差方向后返回。
        3) 双目都失败则返回 eye=None，由调用方处理丢线搜索。

    参数：
        frame : 整帧图像（拼接双目或单目）。
        gate  : 可选 InertiaGate；当前实现不在此函数内使用，保留兼容参数。

    返回：
        result, debug, binary, eye, diag
          - result : 检测结果字典（同 detect_line），失败为 None。
          - debug  : 调试图。
          - binary : 二值图。
          - eye    : "left" / "right" / None。
          - diag   : 诊断信息（两目分别是否成功、最终用了哪目、是否发生切换）。
    """

    # 诊断信息：记录两目检测结果、最终使用哪目、是否从左目切换到右目
    diag = {
        "left": None,
        "right": None,
        "used": None,
        "switch": False,
    }


    # ---------------------------------------------
    # 1. 左目优先
    # ---------------------------------------------

    left = get_left_image(frame)

    result, debug, binary = detect_line(left)

    # 左目检测成功，直接采用
    if result is not None:

        diag["left"] = True
        diag["used"] = "left"
        return result, debug, binary, "left", diag


    # 左目失败，记录并继续尝试右目
    diag["left"] = False


    # ---------------------------------------------
    # 2. 左目丢线，尝试右目
    # ---------------------------------------------

    right = get_right_image(frame)

    if right is None:

        # 单目相机，没有右目可兜底；双目全丢由调用方处理丢线搜索
        return None, debug, binary, None, diag


    r_result, r_debug, r_binary = detect_line(right)

    if r_result is not None:

        # 右目视角误差方向修正（右目若被镜像需把 RIGHT_ERROR_SIGN 设为 -1）
        if RIGHT_ERROR_SIGN != 1:

            r_result["error"] *= RIGHT_ERROR_SIGN
            r_result["lateral_error"] *= RIGHT_ERROR_SIGN
            r_result["heading_error"] *= RIGHT_ERROR_SIGN

        diag["right"] = True
        diag["used"] = "right"
        diag["switch"] = True
        return r_result, r_debug, r_binary, "right", diag


    # 双目都丢线
    diag["right"] = False
    return None, debug, binary, None, diag


# ============================================================
# 主程序
# ============================================================

def main():
    """独立运行时的主循环：仅用于可视化调试，不发送电机控制命令。

    显示调试图与二值图，并按帧计算/显示 status 和 FPS。
    真正的电机控制见 pure_vision_controller.py / controller.py。
    """

    print("====================================")
    print("Stereo Camera Line Following")
    print("====================================")


    # ========================================================
    # 摄像头：用 DirectShow 打开，设置 MJPG 编码与分辨率
    # ========================================================

    cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )


    if not cap.isOpened():

        print("摄像头打开失败")

        return


    # ========================================================
    # PID 控制器与丢线搜索状态
    # ========================================================

    pid = PIDController(

        KP,

        KI,

        KD,

        MAX_STEER
    )

    # 双目全丢线时的丢线搜索状态（投票决定方向）
    gate = InertiaGate()


    # 上一帧时间，用于计算 PID 的 dt
    last_time = time.monotonic()


    # FPS 统计相关变量
    fps_time = last_time

    fps_count = 0

    fps = 0.0


    try:

        while True:

            # =================================================
            # 读取摄像头
            # =================================================

            ret, frame = cap.read()


            if not ret:

                print("Frame read failed")

                continue


            # =================================================
            # 左目
            # =================================================

            left = get_left_image(
                frame
            )


            # 如果以后加入双目标定矫正，
            # 可以在这里换成：
            #
            # left = cv2.remap(
            #     left,
            #     map1_left,
            #     map2_left,
            #     cv2.INTER_LINEAR
            # )
            # （右目同理，用 map1_right / map2_right）


            # =================================================
            # 轨迹检测（左目优先，左目丢线自动切右目）
            # =================================================

            result, debug, binary, eye, diag = detect_best_line(
                frame
            )


            # =================================================
            # 时间间隔（用于 PID 的 dt）
            # =================================================

            now = time.monotonic()

            dt = (
                now
                -
                last_time
            )

            last_time = now


            # =================================================
            # 找到轨迹
            # =================================================

            if result is not None:

                error = result["error"]

                confidence = result["confidence"]


                # ---------------------------------------------
                # PID：误差 -> 视觉转向量，并限制在 ±MAX_STEER
                # ---------------------------------------------

                steer = pid.update(
                    error,
                    dt
                )


                # 应用转向方向符号（实车方向相反时把 STEER_SIGN 设为 -1）
                steer *= STEER_SIGN


                steer = int(
                    np.clip(
                        steer,
                        -MAX_STEER,
                        MAX_STEER
                    )
                )


                # ---------------------------------------------
                # 自适应速度（按误差和置信度调整）
                # ---------------------------------------------

                speed = calculate_speed(
                    error,
                    confidence
                )


                # 当前使用的目：左=绿，右=黄
                eye_label = "L" if eye == "left" else "R"


                # 检测成功：记录本帧转向符号和前进速度，供丢线后投票搜索使用
                gate.update(steer, speed)


                status = (
                    f"TRACK[{eye_label}]  "
                    f"speed={speed}  "
                    f"steer={steer:+d}"
                )


                # 从右目兜底时用黄色，提示已切换到右目
                status_color = (
                    (0, 255, 0) if eye == "left" else (0, 255, 255)
                )


            # =================================================
            # 丢线（双目都没有轨迹）：转圈搜索，不停车
            # =================================================

            else:

                # 丢线搜索：保持上次前进速度 + 按丢线前若干帧投票决定的方向转圈找线
                gate.tick_lost()
                speed = int(gate.inertia_speed())  # 沿用上次前进速度
                steer = int(gate.inertia_steer())  # 投票方向对应的接近最大转向角
                status = f"SEARCH[{'+' if steer > 0 else '-'}]  speed={speed}  steer={steer:+d}"
                status_color = (0, 165, 255)


            # =================================================
            # FPS
            # =================================================

            fps_count += 1


            if (
                now
                -
                fps_time
                >=
                1.0
            ):

                fps = (
                    fps_count
                    /
                    (
                        now
                        -
                        fps_time
                    )
                )

                fps_time = now

                fps_count = 0


            # =================================================
            # 显示信息
            # =================================================

            cv2.putText(

                debug,

                status,

                (
                    20,
                    debug.shape[0] - 45
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.75,

                status_color,

                2
            )


            cv2.putText(

                debug,

                f"FPS: {fps:.1f}",

                (
                    20,
                    debug.shape[0] - 15
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (255, 255, 255),

                2
            )


            cv2.imshow(
                "Line Following",
                debug
            )


            cv2.imshow(
                "Binary",
                binary
            )


            # =================================================
            # 键盘
            # =================================================

            key = (
                cv2.waitKey(1)
                &
                0xFF
            )


            # q / ESC 退出
            if (
                key == ord("q")
                or
                key == 27
            ):

                break


    except KeyboardInterrupt:

        print("\nCtrl+C")


    finally:

        print("Stopping...")


        cap.release()

        cv2.destroyAllWindows()


# ============================================================
# Entry
# ============================================================

if __name__ == "__main__":

    main()
