import cv2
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
MIN_AREA_RATIO = 0.003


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
KD = 0.18

# 最大转向输出
# 最后控制量范围：
#
# -100 ~ +100
#
MAX_STEER = 100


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

    def __init__(
        self,
        kp,
        ki,
        kd,
        output_limit=100
    ):

        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.output_limit = output_limit

        self.integral = 0.0
        self.last_error = 0.0

        # 导数低通滤波
        self.last_derivative = 0.0

        self.first = True


    def reset(self):

        self.integral = 0.0
        self.last_error = 0.0
        self.last_derivative = 0.0
        self.first = True


    def update(self, error, dt):

        if dt <= 0:
            dt = 1e-3


        # ----------------------------------------------------
        # P现在
        # ----------------------------------------------------

        p = error


        # ----------------------------------------------------
        # I过去
        # ----------------------------------------------------

        self.integral += error * dt

        # 防止积分无限增大
        self.integral = np.clip(
            self.integral,
            -1.0,
            1.0
        )


        # ----------------------------------------------------
        # D将来
        # ----------------------------------------------------

        if self.first:

            derivative = 0.0
            self.first = False

        else:

            derivative = (
                error - self.last_error
            ) / dt


        # 简单低通滤波，避免 D 项太抖
        alpha = 0.7

        derivative = (
            alpha * self.last_derivative
            +
            (1 - alpha) * derivative
        )


        self.last_derivative = derivative
        self.last_error = error


        # ----------------------------------------------------
        # PID
        # ----------------------------------------------------

        output = (
            self.kp * p
            +
            self.ki * self.integral
            +
            self.kd * derivative
        )


        output *= self.output_limit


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

    """
    输入：

        左目 BGR 图像

    输出：

        result = {
            "error": ...,
            "lateral_error": ...,
            "heading_error": ...,
            "confidence": ...,
            "target_x": ...
        }

        debug_img
        binary

    error 已经归一化到大约 [-1, 1]

    error > 0:
        轨迹偏右

    error < 0:
        轨迹偏左
    """

    h, w = frame.shape[:2]#(H,W,Channel)只取前两个(H,W)
    #frame为BGR图像，h为高度，w为宽度

    # ========================================================
    # 1. 取 ROI
    # ========================================================

    roi_y0 = int(
        h * ROI_TOP_RATIO
    )

    roi = frame[
        roi_y0:h,
        :
    ].copy()#取了图片下半部分作为ROI，删去的上半部分比例为ROI_TOP_RATIO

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
    # far  : 较远
    # mid  : 中间
    # near : 最近
    #
    # 使用多个位置比单一质心稳定很多
    # ========================================================

    scan_positions = {

        "far": 0.25,

        "mid": 0.55,

        "near": 0.82
    }#几条不同位置线的比例


    centers = {}

    band_half_height = max(
        4,
        int(rh * 0.025)
    )#定义了一个带状区域半高度


    for name, ratio in scan_positions.items():

        y = int(
            rh * ratio
        )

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


        ys, xs = np.where(
            band > 0
        )#寻找所有白色目标点的坐标


        if len(xs) > 20:

            # 中位数比平均值更抗异常点
            cx = int(
                np.median(xs)
            )

            centers[name] = (
                cx,
                y
            )#定义了画面中点


    # 至少需要两个有效扫描点
    if len(centers) < 2:

        return None, debug, binary


    # ========================================================
    # 10. 计算轨迹目标中心
    #
    # 越靠近车的点权重越高
    # ========================================================

    weights = {

        "far": 0.20,

        "mid": 0.30,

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
        rw / 2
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

    """
    直线 -> 快
    转弯 -> 慢
    """


    abs_error = min(
        abs(error),
        1.0
    )


    # 最大减速比例
    reduction = (
        0.55
        *
        abs_error
    )


    speed = (
        BASE_SPEED
        *
        (1.0 - reduction)
    )


    # 置信度较低时主动降速
    if confidence < 0.5:

        speed *= 0.7


    speed = np.clip(

        speed,

        MIN_SPEED,

        MAX_SPEED
    )


    return int(speed)


# ============================================================
# 获取左目
# ============================================================

def get_left_image(frame):

    if not STEREO_SIDE_BY_SIDE:

        return frame


    h, w = frame.shape[:2]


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
# 主程序
# ============================================================

def main():

    print("====================================")
    print("Stereo Camera Line Following")
    print("====================================")


    # ========================================================
    # 摄像头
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
    # PID
    # ========================================================

    pid = PIDController(

        KP,

        KI,

        KD,

        MAX_STEER
    )


    last_time = time.monotonic()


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


            # =================================================
            # 轨迹检测
            # =================================================

            result, debug, binary = detect_line(
                left
            )


            # =================================================
            # 时间间隔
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
                # PID
                # ---------------------------------------------

                steer = pid.update(
                    error,
                    dt
                )


                steer *= STEER_SIGN


                steer = int(
                    np.clip(
                        steer,
                        -MAX_STEER,
                        MAX_STEER
                    )
                )


                # ---------------------------------------------
                # 自适应速度
                # ---------------------------------------------

                speed = calculate_speed(
                    error,
                    confidence
                )


                status = (
                    f"TRACK  "
                    f"speed={speed}  "
                    f"steer={steer:+d}"
                )


                status_color = (
                    0,
                    255,
                    0
                )


            # =================================================
            # 丢线
            # =================================================

            else:

                # 丢线时将计算出的速度、转向归零；当前程序不向车辆发送指令。
                speed = 0

                steer = 0


                pid.reset()


                status = "LINE LOST - speed=0 steer=0"


                status_color = (
                    0,
                    0,
                    255
                )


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
