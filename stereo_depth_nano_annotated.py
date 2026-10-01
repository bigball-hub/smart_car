import cv2
import numpy as np
import time
import argparse
import sys
from collections import deque
from pathlib import Path
from datetime import datetime

# =============================================================================
# Jetson Nano 双目相机 + OpenCV SGBM 实时深度测量（详细注释教学版）
#
# 整体流程：
#
#   双目 USB 相机
#        ↓
#   一帧 1280×480 图像
#        ↓
#   左右拆分
#        ↓
#   左图 640×480 + 右图 640×480
#        ↓
#   畸变校正 + 极线校正
#        ↓
#   SGBM 计算视差 disparity
#        ↓
#   disparity / 16
#        ↓
#   Q 矩阵重投影
#        ↓
#   得到每个像素对应的三维坐标 (X, Y, Z)
#        ↓
#   取画面中央 ROI
#        ↓
#   过滤错误深度 + 中位数
#        ↓
#   输出前方障碍物距离
#
#
# 最重要的三个公式：
#
# 1. 视差：
#
#       d = x_L - x_R
#
#    其中：
#       x_L：空间点在左图中的横坐标
#       x_R：空间点在右图中的横坐标
#
#
# 2. 双目深度：
#
#             f * B
#       Z = ---------
#              d
#
#    其中：
#       f：焦距（单位必须是 pixel）
#       B：左右相机基线距离
#       d：视差
#       Z：深度
#
#    所以：
#
#       d 越大 → 物体越近
#       d 越小 → 物体越远
#
#
# 3. OpenCV Q 矩阵重投影：
#
#       (x, y, d)  --Q-->  (X, Y, Z)
#
#    也就是说，OpenCV 已经把校正后的双目几何关系封装进 Q，
#    因此本程序不需要手工写 Z = fB/d，
#    而是直接使用：
#
#       cv2.reprojectImageTo3D()
#
#
# =============================================================================


# =============================================================================
# 1. 用户可调整参数
# =============================================================================

# Linux / Jetson Nano 下：
#
#   CAMERA_ID = 0  →  /dev/video0
#   CAMERA_ID = 1  →  /dev/video1
#
# 如果不知道摄像头编号，可在 Nano 上执行：
#
#   ls /dev/video*
#
CAMERA_ID = 0

# Windows 笔记本的 0 号通常可能是内置摄像头，外接相机可尝试 1、2。
# 示例：python stereo_depth_nano_annotated.py --camera-id 1
parser = argparse.ArgumentParser(description="USB 双目相机实时测距（Windows / Linux）")
parser.add_argument("--camera-id", type=int, default=CAMERA_ID,
                    help="摄像头编号，默认 0；外接相机可尝试 1 或 2")
parser.add_argument("--backend", choices=("auto", "dshow", "msmf", "v4l2"),
                    default="auto", help="摄像头接口，默认按操作系统选择")
parser.add_argument("--test-seconds", type=float, default=0,
                    help="测试指定秒数后退出并输出统计；默认 0 表示手动退出")
parser.add_argument("--diagnostics", action="store_true",
                    help="显示原始左右图和带水平参考线的校正图；按 s 保存")
parser.add_argument("--swap-lr", action="store_true",
                    help="将输入的右半幅作为左相机；仅用于检查输入顺序")
parser.add_argument("--calibration-confirmed", action="store_true",
                    help="兼容旧命令；现在加载标定文件后自动启用测距")
parser.add_argument("--calibration", type=Path,
                    default=Path(__file__).resolve().parent / "标定" / "stereo_calibration.npz",
                    help="本机双目标定 NPZ，默认读取项目内 标定/stereo_calibration.npz")
args = parser.parse_args()
if not np.isfinite(args.test_seconds) or args.test_seconds < 0:
    parser.error("--test-seconds 必须为有限的非负数")
CAMERA_ID = args.camera_id

# 从实际标定结果读取参数；文件缺失或无效时停止，不回退到示例参数。
with np.load(args.calibration, allow_pickle=False) as calibration:
    calibration_data = {key: calibration[key].copy() for key in
                        ("K1", "D1", "K2", "D2", "R", "T", "image_size")}
for key, value in calibration_data.items():
    if not np.isfinite(value).all():
        raise ValueError(f"标定参数 {key} 含有非有限数值")
for key in ("K1", "K2", "R"):
    if calibration_data[key].shape != (3, 3):
        raise ValueError(f"标定参数 {key} 必须为 3×3 矩阵")
if calibration_data["T"].size != 3 or np.linalg.norm(calibration_data["T"]) <= 0:
    raise ValueError("标定参数 T 必须包含三个分量且基线不能为零")
calibration_size = calibration_data["image_size"]
if (calibration_size.shape != (2,) or np.any(calibration_size <= 0)
        or np.any(calibration_size != np.floor(calibration_size))):
    raise ValueError("image_size 必须为正整数 [宽, 高]")
args.calibration_confirmed = True


# 每个单目画面的尺寸
#
# 你的双目摄像头输出的是：
#
#   ┌───────────────┬───────────────┐
#   │ 左图 640×480  │ 右图 640×480  │
#   └───────────────┴───────────────┘
#
# 所以整个 USB 视频流是：
#
#   1280 × 480
#
IMAGE_WIDTH, IMAGE_HEIGHT = map(int, calibration_size)


# 如果 Nano 接着显示器、有桌面环境：
#
#   SHOW_WINDOWS = True
#
# 如果只是纯 SSH 登录、没有图形界面：
#
#   SHOW_WINDOWS = False
#
# 否则 cv2.imshow() 可能报：
#
#   cannot connect to display
#
SHOW_WINDOWS = True


# 标定时方格边长以毫米填写，T 和 Q 重建坐标的长度单位也为毫米。
# 当前文件记录的方格边长为 23.7 mm；乘 0.001 转换为米。
DEPTH_TO_M = 0.001


# -------------------------------------------------------------------------
# 中央 ROI 大小
# -------------------------------------------------------------------------
#
# 我们不直接取中心一个像素，因为单个像素很容易：
#
#   - 匹配失败
#   - 落在物体边缘
#   - 落在反光处
#   - 被噪声污染
#
# 因此取中央一个区域：
#
#   ROI_HALF_SIZE = 25
#
# 实际区域大约：
#
#   50 × 50 pixel
#
ROI_HALF_SIZE = 25


# -------------------------------------------------------------------------
# 有效深度范围
# -------------------------------------------------------------------------
#
# 双目匹配失败时可能出现：
#
#   NaN
#   inf
#   负深度
#   极大深度
#
# 所以这里过滤掉明显不合理值。
#
MIN_DEPTH_M = 0.20
MAX_DEPTH_M = 10.0


# =============================================================================
# 2. 从标定文件读取左右相机内参和畸变系数
# =============================================================================
left_camera_matrix = calibration_data["K1"].astype(np.float64)
left_distortion = calibration_data["D1"].astype(np.float64)
right_camera_matrix = calibration_data["K2"].astype(np.float64)
right_distortion = calibration_data["D2"].astype(np.float64)

# 3. 外参：X_right = R @ X_left + T，将左相机坐标转换到右相机坐标。
R = calibration_data["R"].astype(np.float64)
T = calibration_data["T"].astype(np.float64).reshape(3, 1)

size = (IMAGE_WIDTH, IMAGE_HEIGHT)


# =============================================================================
# 4. stereoRectify：为什么要做极线校正？
# =============================================================================
#
# 理想双目几何希望同一个空间点满足：
#
#   y_L = y_R
#
# 也就是说，同一个点在左右图中应该位于同一水平线上：
#
#
#   LEFT:
#
#   ---------------●-------------
#
#
#   RIGHT:
#
#   -----------●-----------------
#
#
# 此时只需要横向寻找：
#
#   d = x_L - x_R
#
#
# 但真实摄像头安装不可能绝对水平，
# 所以原始图像中同一个点通常既有横向偏移，也有纵向偏移。
#
# stereoRectify() 的作用：
#
#   根据：
#
#       K_L, D_L
#       K_R, D_R
#       R, T
#
#   计算出如何分别旋转、投影左右图，
#   使得对应点重新落到同一条水平线上。
#
#
# 输出参数：
#
#   R1：左图校正旋转矩阵
#   R2：右图校正旋转矩阵
#   P1：左图校正后的投影矩阵
#   P2：右图校正后的投影矩阵
#   Q ：视差 → 三维坐标的重投影矩阵
#
#
# flags=cv2.CALIB_ZERO_DISPARITY：
#
#   尽量让校正后的左右相机主点在同一位置，
#   方便后续双目匹配。
#
# alpha=0：
#
#   尽量裁掉校正后出现的黑边，
#   保留有效区域。
#
# =============================================================================

R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(
    left_camera_matrix,
    left_distortion,
    right_camera_matrix,
    right_distortion,
    size,
    R,
    T,
    flags=cv2.CALIB_ZERO_DISPARITY,
    alpha=0
)


# =============================================================================
# 5. 为什么要 initUndistortRectifyMap？
# =============================================================================
#
# stereoRectify() 只是算出：
#
#   "应该怎么校正"
#
# 它还没有真正修改图像。
#
# initUndistortRectifyMap() 会提前生成：
#
#   原始图像坐标  →  校正后图像坐标
#
# 的查找表。
#
#
# 为什么 map 要放在 while 循环外面？
#
# 因为：
#
#   相机内参、外参都是固定的，
#   每一帧不需要重新计算 map。
#
# 如果把 map 的计算放到 while True 里面，
# 会浪费大量 CPU，降低 Nano 的 FPS。
#
#
# CV_16SC2：
#
#   使用定点格式 map，
#   通常比浮点 map 更适合实时 remap。
#
# =============================================================================

left_map1, left_map2 = cv2.initUndistortRectifyMap(
    left_camera_matrix,
    left_distortion,
    R1,
    P1,
    size,
    cv2.CV_16SC2
)

right_map1, right_map2 = cv2.initUndistortRectifyMap(
    right_camera_matrix,
    right_distortion,
    R2,
    P2,
    size,
    cv2.CV_16SC2
)


# =============================================================================
# 6. SGBM 参数
# =============================================================================
#
# SGBM = Semi-Global Block Matching
#
# 它的核心任务是：
#
#   对左图某个点 (x, y)
#
# 尝试：
#
#   d = 0
#   d = 1
#   d = 2
#   ...
#
# 并比较：
#
#   Left(x, y)
#
# 和：
#
#   Right(x-d, y)
#
# 哪个匹配最好。
#
#
# 这和深度学习 Cost Volume 的核心思想很像：
#
#   "对一个像素枚举很多候选视差"
#
# 只是 SGBM 使用手工设计的匹配代价 + 半全局优化，
# 而 PSMNet 等深度学习方法使用 CNN + Cost Volume + 3D CNN。
#
# =============================================================================


# -------------------------------------------------------------------------
# blockSize
# -------------------------------------------------------------------------
#
# 为什么不能只比较一个像素？
#
# 因为：
#
#   白墙、天空、重复纹理
#
# 中一个像素往往没有辨识度。
#
# 所以 SGBM 会看一个小邻域。
#
# blockSize = 5：
#
#   大约使用 5×5 局部区域进行匹配。
#
#
# 太小：
#   容易被噪声影响。
#
# 太大：
#   会把前景和背景混在一起，
#   物体边缘容易被抹平。
#
# 所以 5 是一个比较合适的起点。
#
BLOCK_SIZE = 5


# -------------------------------------------------------------------------
# numDisparities
# -------------------------------------------------------------------------
#
# 表示搜索的视差范围。
#
# NUM_DISPARITIES = 128：
#
#   大致搜索：
#
#       d = 0 ~ 127
#
#
# 为什么它和最近测距有关？
#
# 因为：
#
#             fB
#       Z = -------
#              d
#
#
# d 越大，物体越近。
#
#
# 你的参数大致：
#
#   f ≈ 417 pixel
#   B ≈ 120.3 mm
#
# 那么：
#
#   fB ≈ 50165
#
# 如果：
#
#   d = 128
#
# 则：
#
#   Z ≈ 50165 / 128
#     ≈ 392 mm
#     ≈ 0.39 m
#
# 所以 128 的视差范围，
# 大致可以覆盖约 40 cm 及以上的物体。
#
#
# 注意：
#
# OpenCV 要求 numDisparities 必须是 16 的倍数。
#
NUM_DISPARITIES = 128


MIN_DISPARITY = 0


# 输入 SGBM 的图像已经转成灰度图，所以通道数是 1。
#
# 原代码虽然已经把图转成灰度，
# 但 P1/P2 仍使用了 img_channels = 3，
# 这里改成 1 更符合实际输入。
#
IMG_CHANNELS = 1


# -------------------------------------------------------------------------
# P1 / P2：视差平滑惩罚
# -------------------------------------------------------------------------
#
# 如果每个像素完全独立选择视差，
# 可能得到：
#
#   20 20 21 20 20
#   20 20 80 20 20
#   20 21 20 20 20
#
# 中间突然出现 d=80，
# 通常是错误匹配。
#
#
# 现实中，同一物体表面的深度通常连续，
# 所以邻近像素的视差也应该相对连续。
#
#
# P1：
#   小幅视差变化的惩罚
#
# P2：
#   大幅视差变化的惩罚
#
# 并且：
#
#   P2 > P1
#
#
# 但并不是禁止大变化，
# 因为物体边缘本身就应该允许深度突变。
#
# =============================================================================

stereo = cv2.StereoSGBM_create(
    minDisparity=MIN_DISPARITY,

    # 必须是 16 的倍数
    numDisparities=NUM_DISPARITIES,

    blockSize=BLOCK_SIZE,

    P1=8 * IMG_CHANNELS * BLOCK_SIZE * BLOCK_SIZE,

    P2=32 * IMG_CHANNELS * BLOCK_SIZE * BLOCK_SIZE,

    # 左右一致性检查
    disp12MaxDiff=1,

    # 预滤波截断
    preFilterCap=63,

    # 唯一性约束：
    # 如果最佳匹配和第二最佳匹配太接近，
    # 说明这个位置可能不可靠。
    uniquenessRatio=10,

    # 去除小面积错误视差块
    speckleWindowSize=100,
    speckleRange=2,

    # 为什么使用 SGBM_3WAY？
    #
    # 原代码使用 MODE_HH，
    # 计算量比较大。
    #
    # Nano 更关心实时性，
    # 所以这里使用 3WAY：
    #
    #   略减少优化方向
    #   ↓
    #   减少计算量
    #   ↓
    #   提高实时 FPS
    #
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)


# =============================================================================
# 7. 打开 Windows 笔记本 / Jetson Nano 摄像头
# =============================================================================
#
# 原 Windows 代码使用：
#
#   cv2.CAP_DSHOW
#
# DSHOW = DirectShow，是 Windows 的摄像头接口。
#
#
# Jetson Nano 是 Linux / Ubuntu，
# 所以更适合使用：
#
#   cv2.CAP_V4L2
#
# V4L2 = Video4Linux2
#
# =============================================================================

backend_name = args.backend
if backend_name == "auto":
    backend_name = "dshow" if sys.platform == "win32" else (
        "v4l2" if sys.platform.startswith("linux") else "auto"
    )
backend = {
    "auto": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "v4l2": cv2.CAP_V4L2,
}[backend_name]
capture = cv2.VideoCapture(CAMERA_ID, backend)


if not capture.isOpened():
    capture.release()
    print(f"[ERROR] 无法打开摄像头 {CAMERA_ID}，接口：{backend_name}")
    print("请检查 USB 连接，关闭占用相机的软件，并尝试 --camera-id 1 或 2。")
    if sys.platform == "win32":
        print("请允许桌面应用访问摄像头；也可尝试 --backend msmf。")
    else:
        print("Linux 可执行 ls /dev/video* 检查设备编号。")
    raise SystemExit(1)


# -------------------------------------------------------------------------
# 为什么使用 MJPG？
# -------------------------------------------------------------------------
#
# 1280×480×30 FPS 的原始视频数据量比较大。
#
# MJPEG 可以让摄像头端先压缩帧，
# 再通过 USB 传到 Nano，
# 可以明显降低 USB 带宽压力。
#
# 对很多 USB 双目摄像头，
# MJPG 更容易稳定达到 1280×480 @ 30 FPS。
#
capture.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)


# 整个视频流必须是：
#
#   1280 × 480
#
capture.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    IMAGE_WIDTH * 2
)

capture.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    IMAGE_HEIGHT
)


# 尝试设置 30 FPS
capture.set(
    cv2.CAP_PROP_FPS,
    30
)


# 读取摄像头实际接受的参数
actual_width = int(
    capture.get(cv2.CAP_PROP_FRAME_WIDTH)
)

actual_height = int(
    capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

actual_fps = capture.get(
    cv2.CAP_PROP_FPS
)


print("====================================================")
print("Stereo camera opened")
print(f"Camera ID        : {CAMERA_ID}")
print(f"Backend          : {backend_name}")
print(f"Requested size   : {IMAGE_WIDTH * 2} x {IMAGE_HEIGHT}")
print(f"Actual size      : {actual_width} x {actual_height}")
print(f"Camera FPS       : {actual_fps:.1f}")
print(f"Calibration      : {args.calibration.resolve()}")
print(f"Calibration time : {datetime.fromtimestamp(args.calibration.stat().st_mtime):%Y-%m-%d %H:%M:%S}")
print(f"Baseline |T|     : {np.linalg.norm(T):.3f} mm")
print("Press q to quit; in diagnostics mode press s to save a stereo pair.")
if not args.calibration_confirmed:
    print("[WARNING] 标定参数未确认：仅检查图像和帧率，不显示米制距离。")
print("====================================================")


# 如果摄像头没有真的进入 1280×480，
# 后面的左右切分就会错误。
if (
    actual_width != IMAGE_WIDTH * 2
    or
    actual_height != IMAGE_HEIGHT
):
    print("[WARNING] 摄像头实际分辨率不是 1280×480。")
    print("将以实际读取的帧尺寸为准；请确认选中输出左右拼接画面的双目相机。")
    if sys.platform.startswith("linux"):
        print(f"    v4l2-ctl --list-formats-ext -d /dev/video{CAMERA_ID}")


# =============================================================================
# 8. 主循环
# =============================================================================

# perf_counter 是单调高精度计时器，不受系统时钟调整影响。
# FPS 按完整循环计时，包含采集、算法、终端输出、绘图和 waitKey。
# 最近 30 帧统计用于显示；累计统计包含启动后的首帧，不剔除预热帧。
recent_timings = deque(maxlen=30)
total_frames = 0
total_loop_s = total_read_s = total_process_s = 0.0
fps = 0.0
last_report = time.perf_counter()


try:

    while True:

        # ---------------------------------------------------------------------
        # Step 1：读取一帧双目图像
        # ---------------------------------------------------------------------

        frame_start = time.perf_counter()
        key = -1
        ret, frame = capture.read()
        read_end = time.perf_counter()

        if not ret:
            print("\n[WARNING] 摄像头读取失败")
            break


        h_frame, w_frame = frame.shape[:2]


        # 必须与标定分辨率完全一致，裁剪更大的图像也会导致测距错误。
        if (
            w_frame != IMAGE_WIDTH * 2
            or
            h_frame != IMAGE_HEIGHT
        ):

            print(
                f"\n[ERROR] 当前帧尺寸为 "
                f"{w_frame}×{h_frame}，"
                f"无法按两个 "
                f"{IMAGE_WIDTH}×{IMAGE_HEIGHT} "
                f"画面切分。"
            )

            break


        # ---------------------------------------------------------------------
        # Step 2：左右图切分
        # ---------------------------------------------------------------------
        #
        # 原始双目帧：
        #
        #   ┌───────────────┬───────────────┐
        #   │     LEFT      │     RIGHT     │
        #   └───────────────┴───────────────┘
        #
        # 分成：
        #
        #   frame_left
        #   frame_right
        #
        # ---------------------------------------------------------------------

        frame_left = frame[
            0:IMAGE_HEIGHT,
            0:IMAGE_WIDTH
        ]

        frame_right = frame[
            0:IMAGE_HEIGHT,
            IMAGE_WIDTH:IMAGE_WIDTH * 2
        ]

        if args.swap_lr:
            frame_left, frame_right = frame_right, frame_left


        # ---------------------------------------------------------------------
        # Step 3：转灰度
        # ---------------------------------------------------------------------
        #
        # SGBM 主要依赖亮度、纹理、局部结构进行匹配。
        #
        # 使用灰度图：
        #
        #   3 通道 BGR
        #       ↓
        #   1 通道 Gray
        #
        # 可以降低计算量，
        # 对 Jetson Nano 更有利。
        #
        # ---------------------------------------------------------------------

        gray_left = cv2.cvtColor(
            frame_left,
            cv2.COLOR_BGR2GRAY
        )

        gray_right = cv2.cvtColor(
            frame_right,
            cv2.COLOR_BGR2GRAY
        )


        # ---------------------------------------------------------------------
        # Step 4：畸变校正 + 极线校正
        # ---------------------------------------------------------------------
        #
        # remap() 实际完成两件事：
        #
        # 1. 镜头畸变矫正
        #
        # 2. 左右相机姿态差异校正
        #
        #
        # 最终目标：
        #
        #   同一个空间点在左右图中位于同一水平线上。
        #
        #   LEFT:
        #
        #       ------------●--------
        #
        #   RIGHT:
        #
        #       -------●-------------
        #
        #
        # 此时 SGBM 只需要沿水平方向搜索，
        # 不需要做二维搜索。
        #
        # ---------------------------------------------------------------------

        rect_left = cv2.remap(
            gray_left,
            left_map1,
            left_map2,
            cv2.INTER_LINEAR
        )

        rect_right = cv2.remap(
            gray_right,
            right_map1,
            right_map2,
            cv2.INTER_LINEAR
        )


        # ---------------------------------------------------------------------
        # Step 5：SGBM 计算视差
        # ---------------------------------------------------------------------
        #
        # 对左图像素 (x, y)，
        # SGBM 本质上尝试：
        #
        #   d = 0
        #   d = 1
        #   d = 2
        #   ...
        #
        # 对应检查：
        #
        #   Left(x, y)
        #
        # 是否与：
        #
        #   Right(x-d, y)
        #
        # 匹配。
        #
        #
        # 最终得到：
        #
        #   disparity(y, x)
        #
        # 即每个像素的视差。
        #
        #
        # 非常重要：
        #
        # OpenCV StereoSGBM 的输出并不直接是 d，
        #
        # 而是：
        #
        #   16 * d
        #
        #
        # 这是为了用整数保存亚像素精度。
        #
        # 例如真实视差：
        #
        #   d = 20.5
        #
        # OpenCV 可能保存：
        #
        #   20.5 × 16 = 328
        #
        # 所以后面必须：
        #
        #   disparity /= 16.0
        #
        # ---------------------------------------------------------------------

        disparity = stereo.compute(
            rect_left,
            rect_right
        ).astype(np.float32)


        # 恢复真正的像素视差
        disparity /= 16.0


        # ---------------------------------------------------------------------
        # Step 6：利用 Q 将视差变成三维坐标
        # ---------------------------------------------------------------------
        #
        # 我们现在已经知道：
        #
        #   (x, y, d)
        #
        # OpenCV 使用 Q 进行：
        #
        #   (x, y, d)
        #        ↓
        #       Q
        #        ↓
        #   (X, Y, Z)
        #
        #
        # 其中：
        #
        #   X：三维空间左右方向位置
        #   Y：三维空间上下方向位置
        #   Z：三维空间前后方向深度
        #
        #
        # 所以：
        #
        #   points_3d[y, x]
        #
        # 就是：
        #
        #   [X, Y, Z]
        #
        #
        #
        # 为什么不手工使用：
        #
        #       Z = fB/d
        #
        # 当然可以，
        # 但 Q 已经包含：
        #
        #   校正后的焦距
        #   校正后的主点
        #   基线关系
        #
        # 所以直接使用 Q 更规范。
        #
        # ---------------------------------------------------------------------

        points_3d = cv2.reprojectImageTo3D(
            disparity,
            Q,
            handleMissingValues=False
        )


        # points_3d[:, :, 2]
        #
        # 表示所有像素对应的 Z 深度。
        #
        # 如果标定单位是 mm：
        #
        #   Z_mm × 0.001 = Z_m
        #
        depth_m = (
            points_3d[:, :, 2]
            * DEPTH_TO_M
        )


        # ---------------------------------------------------------------------
        # Step 7：取图像中央 ROI
        # ---------------------------------------------------------------------
        #
        # 为什么不直接：
        #
        #   depth_m[240, 320]
        #
        # 因为单个像素可能：
        #
        #   - 恰好匹配失败
        #   - 在物体边缘
        #   - 是反光区域
        #   - 是无纹理区域
        #
        # 所以取一个 50×50 左右的区域。
        #
        # ---------------------------------------------------------------------

        h, w = disparity.shape

        cx = w // 2
        cy = h // 2

        x1 = max(
            cx - ROI_HALF_SIZE,
            0
        )

        x2 = min(
            cx + ROI_HALF_SIZE,
            w
        )

        y1 = max(
            cy - ROI_HALF_SIZE,
            0
        )

        y2 = min(
            cy + ROI_HALF_SIZE,
            h
        )


        roi_disp = disparity[
            y1:y2,
            x1:x2
        ]

        roi_depth = depth_m[
            y1:y2,
            x1:x2
        ]


        # ---------------------------------------------------------------------
        # Step 8：过滤无效深度
        # ---------------------------------------------------------------------
        #
        # 双目匹配失败时可能出现：
        #
        #   disparity <= 0
        #   NaN
        #   inf
        #   负深度
        #   极大深度
        #
        # 所以只保留：
        #
        #   有效视差
        #   有限数值
        #   合理测距范围
        #
        # ---------------------------------------------------------------------

        valid_mask = (
            np.isfinite(roi_depth)
            &
            np.isfinite(roi_disp)
            &
            (roi_disp > MIN_DISPARITY + 0.5)
            &
            (roi_depth > MIN_DEPTH_M)
            &
            (roi_depth < MAX_DEPTH_M)
        )


        valid_depth = roi_depth[
            valid_mask
        ]


        # ---------------------------------------------------------------------
        # Step 9：为什么使用中位数？
        # ---------------------------------------------------------------------
        #
        # 假设 ROI 深度：
        #
        #   [1.01, 1.02, 0.99, 1.03, 1.01, 8.70]
        #
        #
        # 如果求平均：
        #
        #   ≈ 2.29 m
        #
        # 被 8.70 这个错误点严重影响。
        #
        #
        # 如果求中位数：
        #
        #   ≈ 1.015 m
        #
        # 更接近真实距离。
        #
        #
        # 所以：
        #
        #   median
        #
        # 对双目深度中的异常值非常稳健。
        #
        # ---------------------------------------------------------------------

        # 有效点比例仅用于排除明显稀疏匹配，不代表标定或距离已准确。
        valid_ratio = valid_depth.size / roi_depth.size
        if args.calibration_confirmed and valid_ratio >= 0.5:

            distance_m = float(
                np.median(valid_depth)
            )

            distance_text = (
                f"{distance_m:.2f} m"
            )

        else:

            distance_m = None

            distance_text = "Invalid" if args.calibration_confirmed else "UNCALIBRATED"


        # ---------------------------------------------------------------------
        # Step 10：计算 FPS
        # ---------------------------------------------------------------------
        #
        # 为什么 FPS 对小车很重要？
        #
        # 如果：
        #
        #   FPS = 2
        #
        # 那么：
        #
        #   每 0.5 秒才更新一次距离
        #
        # 小车如果速度 1 m/s，
        # 这期间已经走了 0.5 m。
        #
        #
        # 如果：
        #
        #   FPS = 15
        #
        # 那么：
        #
        #   每约 0.067 秒更新一次
        #
        # 实时性就好很多。
        #
        # ---------------------------------------------------------------------

        process_end = time.perf_counter()
        # 窗口显示上一帧结束后更新的最近 30 帧 FPS，首帧显示 0。


        # ---------------------------------------------------------------------
        # Step 11：终端实时输出
        # ---------------------------------------------------------------------

        if SHOW_WINDOWS:

            # 将校正后的灰度图重新转成 BGR，
            # 这样才能在上面画彩色矩形和文字。
            left_show = cv2.cvtColor(
                rect_left,
                cv2.COLOR_GRAY2BGR
            )

            right_show = cv2.cvtColor(
                rect_right,
                cv2.COLOR_GRAY2BGR
            )


            # 在左图画出中央测距区域
            cv2.rectangle(
                left_show,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )


            # 中心点
            cv2.circle(
                left_show,
                (cx, cy),
                3,
                (0, 0, 255),
                -1
            )


            # 距离文字
            cv2.putText(
                left_show,
                f"Distance: {distance_text}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )


            # FPS 文字
            cv2.putText(
                left_show,
                f"FPS: {fps:.1f}",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )


            # -----------------------------------------------------------------
            # Step 13：视差图可视化
            # -----------------------------------------------------------------
            #
            # 注意：
            #
            # 这里的颜色图只用于“看起来直观”，
            # 不参与真正的距离计算。
            #
            #
            # 我们固定把：
            #
            #   0 ~ NUM_DISPARITIES
            #
            # 映射到：
            #
            #   0 ~ 255
            #
            # 而不是每一帧用 normalize 自动拉伸。
            #
            # 原因：
            #
            #   如果每帧自动 normalize，
            #   相同距离在不同帧可能显示成不同颜色，
            #   会造成视觉上的颜色跳动。
            #
            # -----------------------------------------------------------------

            disp_vis = disparity.copy()


            valid_disp = (
                disp_vis > MIN_DISPARITY
            )


            disp_normalized = np.zeros_like(
                disp_vis,
                dtype=np.uint8
            )


            if np.any(valid_disp):

                scaled = (
                    (
                        disp_vis
                        - MIN_DISPARITY
                    )
                    /
                    float(NUM_DISPARITIES)
                    *
                    255.0
                )


                scaled = np.clip(
                    scaled,
                    0,
                    255
                )


                disp_normalized[
                    valid_disp
                ] = scaled[
                    valid_disp
                ].astype(
                    np.uint8
                )


            # 将灰度视差图转成伪彩色
            disparity_color = cv2.applyColorMap(
                disp_normalized,
                cv2.COLORMAP_JET
            )


            # 无效区域显示成黑色
            disparity_color[
                ~valid_disp
            ] = 0


            # -----------------------------------------------------------------
            # 显示三个窗口
            # -----------------------------------------------------------------

            cv2.imshow(
                "Left Rectified",
                left_show
            )

            cv2.imshow(
                "Right Rectified",
                right_show
            )

            cv2.imshow(
                "Disparity",
                disparity_color
            )

            cv2.putText(left_show, f"ROI valid: {valid_ratio:.0%}",
                        (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 2)
            cv2.imshow("Left Rectified", left_show)
            if args.diagnostics:
                raw_pair = np.hstack((frame_left, frame_right))
                rect_pair = cv2.cvtColor(np.hstack((rect_left, rect_right)),
                                         cv2.COLOR_GRAY2BGR)
                for line_y in range(0, IMAGE_HEIGHT, 40):
                    cv2.line(rect_pair, (0, line_y),
                             (IMAGE_WIDTH * 2 - 1, line_y), (0, 255, 0), 1)
                cv2.imshow("Raw pair: left | right", raw_pair)
                cv2.imshow("Rectified alignment: left | right", rect_pair)


            # 按 q 退出
            key = (
                cv2.waitKey(1)
                & 0xFF
            )
            if key == ord("s") and args.diagnostics:
                save_dir = Path(__file__).resolve().parent / "stereo_diagnostics" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                save_dir.mkdir(parents=True, exist_ok=False)
                saved = [cv2.imwrite(str(save_dir / name), img) for name, img in (
                    ("raw_usb.png", frame), ("left.png", frame_left),
                    ("right.png", frame_right), ("rectified_alignment.png", rect_pair))]
                print(f"\n{'Saved' if all(saved) else 'SAVE FAILED'}: {save_dir}")

        frame_end = time.perf_counter()
        loop_s = frame_end - frame_start
        read_s = read_end - frame_start
        process_s = process_end - read_end
        recent_timings.append((loop_s, read_s, process_s))
        total_frames += 1
        total_loop_s += loop_s
        total_read_s += read_s
        total_process_s += process_s
        fps = len(recent_timings) / sum(t[0] for t in recent_timings)

        if frame_end - last_report >= 1.0:
            count = len(recent_timings)
            read_ms = 1000 * sum(t[1] for t in recent_timings) / count
            process_ms = 1000 * sum(t[2] for t in recent_timings) / count
            print(f"\rDistance: {distance_text:>8} | FPS(30): {fps:5.1f} | "
                  f"Avg FPS: {total_frames / total_loop_s:5.1f} | "
                  f"Read: {read_ms:6.1f} ms | Process: {process_ms:6.1f} ms | "
                  f"Frames: {total_frames}", end="", flush=True)
            last_report = frame_end

        # 将统计与终端输出耗时也计入这一帧的完整循环耗时。
        overhead_s = time.perf_counter() - frame_end
        total_loop_s += overhead_s
        recent_timings[-1] = (loop_s + overhead_s, read_s, process_s)
        if key == ord("q") or (
            args.test_seconds > 0 and total_loop_s >= args.test_seconds
        ):
            break


# Ctrl + C 时可以正常退出
except KeyboardInterrupt:

    print("\nStopped by user.")


# =============================================================================
# 9. 程序退出时释放资源
# =============================================================================
#
# finally 的意义：
#
# 不管是：
#
#   - 正常按 q
#   - Ctrl + C
#   - 中间发生异常
#
# 都尽量释放摄像头，
# 否则下一次运行时可能出现：
#
#   Camera busy
#
# =============================================================================

finally:

    capture.release()

    if SHOW_WINDOWS:
        cv2.destroyAllWindows()

    print("\nCamera released.")
    if total_frames:
        print("=== FPS test summary (includes startup frames) ===")
        print(f"Frames: {total_frames} | Duration: {total_loop_s:.2f} s")
        print(f"Average FPS: {total_frames / total_loop_s:.2f}")
        print(f"Average frame: {1000 * total_loop_s / total_frames:.2f} ms")
        print(f"Average capture.read: {1000 * total_read_s / total_frames:.2f} ms")
        print(f"Average processing: {1000 * total_process_s / total_frames:.2f} ms")
    else:
        print("No complete frames; FPS measurement unavailable.")


# =============================================================================
# 10. 整套程序最终可以这样理解
# =============================================================================
#
# ① 摄像头输出：
#
#       LEFT | RIGHT
#
#
# ② 用标定参数：
#
#       K_L, D_L
#       K_R, D_R
#       R, T
#
#    进行畸变和极线校正。
#
#
# ③ SGBM 做的事情：
#
#       Left(x, y)
#
#    对比：
#
#       Right(x-d, y)
#
#    枚举很多 d，
#    找到最佳匹配。
#
#
# ④ 得到视差：
#
#       d = x_L - x_R
#
#
# ⑤ Q 矩阵：
#
#       (x, y, d)
#           ↓
#          Q
#           ↓
#       (X, Y, Z)
#
#
# ⑥ 最终我们只取：
#
#       Z
#
#    作为障碍物距离。
#
#
# ⑦ 中央 ROI：
#
#    不相信一个像素，
#    而是使用一块区域内的大量深度。
#
#
# ⑧ 过滤无效值后取中位数：
#
#       distance = median(valid_Z)
#
#
# 最终得到：
#
#       Distance: 1.23 m
#
#
# 后续如果要接 STM32，
# 就可以根据这个 distance 做：
#
#       distance > 1.0 m
#           → 正常前进
#
#       0.5 m < distance <= 1.0 m
#           → 减速
#
#       0.3 m < distance <= 0.5 m
#           → 避障 / 转向
#
#       distance <= 0.3 m
#           → 停车
#
#
# =============================================================================
