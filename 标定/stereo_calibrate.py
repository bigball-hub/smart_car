# 流程：成对读取棋盘图 → 检测角点 → 分别标定左右相机 → 求相机间位姿
#       → 计算立体校正参数及映射 → 保存为 NPZ，供后续双目测距使用。
import cv2
import numpy as np
import glob
import os
from pathlib import Path


def read_image(path):
    # NumPy 读取文件字节，OpenCV 只负责解码，兼容 Windows 中文文件夹。
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    except (OSError, cv2.error):
        return None


# ============================================================
# 1. 棋盘参数
# ============================================================

# 你的棋盘是 10×7 个方格
# 所以内角点是 9×6
# 顺序为（每行内角点数，每列内角点数），不是方格数量，也不是图像高宽。
PATTERN_SIZE = (9, 6)

# ------------------------------------------------------------
# 非常重要：
# 改成你打印之后实际测量得到的方格边长
# 单位可以使用 mm
# ------------------------------------------------------------
# 此处若使用毫米，后面得到的平移向量 T、基线和重投影三维坐标也以毫米为单位。
SQUARE_SIZE = 23.7


# ============================================================
# 2. 左右图像路径
# ============================================================

# 所有路径以脚本所在的“标定”文件夹为基准，不受终端工作目录影响。
BASE_DIR = Path(__file__).resolve().parent
LEFT_DIR = BASE_DIR / "stereo_calib" / "left"
RIGHT_DIR = BASE_DIR / "stereo_calib" / "right"
OUTPUT_FILE = BASE_DIR / "stereo_calibration.npz"

# glob 收集 PNG 路径，sorted 按文件名排序；001、002 等补零编号可保持顺序。
# 当前程序按排序后的位置配对，并不会检查左右文件名编号是否一致。
# 因此除数量相同外，还需确保每一对确实来自同一次采集，不能存在错号或漏号。
left_images = sorted(glob.glob(os.path.join(LEFT_DIR, "*.png")))
right_images = sorted(glob.glob(os.path.join(RIGHT_DIR, "*.png")))

if len(left_images) != len(right_images):
    raise ValueError(
        f"左右图像数量不一致！"
        f"left={len(left_images)}, right={len(right_images)}"
    )

print(f"发现 {len(left_images)} 对图像")


# ============================================================
# 3. 构造棋盘的三维世界坐标
# ============================================================
#
# 假设棋盘位于 Z=0 平面
#
# 例如方格尺寸 25 mm：
#
# (0,0,0)
# (25,0,0)
# (50,0,0)
# ...
#
# (0,25,0)
# (25,25,0)
# ...
#
# ============================================================

# 共 9×6=54 个内角点，每点有 X、Y、Z 三个分量，数组形状为 (54, 3)。
objp = np.zeros(
    (PATTERN_SIZE[0] * PATTERN_SIZE[1], 3),
    np.float32
)

# mgrid 生成规则网格索引；转置再展平，使 X 先递增、再换到下一行 Y。
# 仅填写前两列 X、Y，第三列 Z 保持为 0；该坐标系固定在棋盘上。
objp[:, :2] = (
    np.mgrid[
        0:PATTERN_SIZE[0],
        0:PATTERN_SIZE[1]
    ]
    .T
    .reshape(-1, 2)
)

# 将整数网格坐标乘以实测方格边长，转换为有实际长度单位的坐标。
objp *= SQUARE_SIZE


# ============================================================
# 4. 保存所有有效角点
# ============================================================

# 真实世界中的棋盘角点
objpoints = []

# 左相机中的像素角点
imgpoints_left = []

# 右相机中的像素角点
imgpoints_right = []

# OpenCV 标定函数要求 (宽, 高)，与 NumPy 图像 shape 的 (高, 宽) 顺序相反。
# 所有左右图片应使用同一分辨率；当前代码不会逐对检查尺寸一致性。
image_size = None

valid_count = 0


# ============================================================
# 5. 遍历所有左右图像
# ============================================================

# zip 同时取一张左图和一张右图，enumerate 给图像对添加从 0 开始的索引。
for i, (left_path, right_path) in enumerate(
    zip(left_images, right_images)
):

    img_left = read_image(left_path)
    img_right = read_image(right_path)

    if img_left is None or img_right is None:
        print(f"[{i}] 图像读取失败")
        continue

    # 角点检测只需灰度信息；灰度转换不会改变像素位置或图像分辨率。
    gray_left = cv2.cvtColor(
        img_left,
        cv2.COLOR_BGR2GRAY
    )

    gray_right = cv2.cvtColor(
        img_right,
        cv2.COLOR_BGR2GRAY
    )

    image_size = (
        gray_left.shape[1],
        gray_left.shape[0]
    )


    # ========================================================
    # 使用 findChessboardCornersSB
    #
    # SB 是 OpenCV 较新的棋盘角点检测器，
    # 通常比传统 findChessboardCorners 更稳定
    # ========================================================

    # ret 表示是否检测到完整棋盘；成功时 corners 保存有序的亚像素坐标，
    # 通常形状为 (54, 1, 2)，最后两个数分别是图像中的 x、y。
    # SB 检测器本身提供亚像素结果，此处没有额外调用 cornerSubPix。
    ret_left, corners_left = cv2.findChessboardCornersSB(
        gray_left,
        PATTERN_SIZE
    )

    ret_right, corners_right = cv2.findChessboardCornersSB(
        gray_right,
        PATTERN_SIZE
    )


    # ========================================================
    # 必须左右两张图都检测成功
    # ========================================================

    if ret_left and ret_right:

        # 一组世界点对应一组左图像素点和一组右图像素点，三份列表必须同步添加。
        # 各次拍摄使用相同棋盘几何，但棋盘相对相机的姿态可以不同。
        # 左右角点还必须对应相同物理角点；检测成功本身不保证配对方向一定正确。
        objpoints.append(objp.copy())

        imgpoints_left.append(
            corners_left.astype(np.float32)
        )

        imgpoints_right.append(
            corners_right.astype(np.float32)
        )

        valid_count += 1

        print(
            f"[{i:02d}] OK : "
            f"{os.path.basename(left_path)}"
        )

    else:

        print(
            f"[{i:02d}] FAIL "
            f"left={ret_left}, "
            f"right={ret_right}"
        )


print("\n============================")
print(f"有效图像对：{valid_count}")
print("============================\n")


# 这是当前程序设置的最低数量门槛，并非达到该数量就保证精度。
# 采集时还需要让棋盘覆盖不同位置、距离和倾角，而非重复拍摄同一姿态。
if valid_count < 10:
    raise RuntimeError(
        "有效标定图片太少，建议至少准备 15~20 对。"
    )


# ============================================================
# 6. 左相机单目标定
# ============================================================

print("开始左相机标定...")

# 两个 None 表示不提供初始内参和畸变系数，由 OpenCV 估计。
# K1 为 3×3 内参矩阵：[[fx,0,cx], [0,fy,cy], [0,0,1]]，焦距单位为像素。
# D1 默认包含 k1,k2,p1,p2,k3：前三个 k 系数描述径向畸变，p 描述切向畸变。
# rvecs1、tvecs1 为各次拍摄中棋盘坐标系到左相机坐标系的旋转向量和平移。
# rms_left 是重投影均方根误差，单位为像素；不是距离误差，也不是准确率。
rms_left, K1, D1, rvecs1, tvecs1 = cv2.calibrateCamera(
    objpoints,
    imgpoints_left,
    image_size,
    None,
    None
)

print("Left RMS =", rms_left)

print("\nK1 =")
print(K1)

print("\nD1 =")
print(D1)


# ============================================================
# 7. 右相机单目标定
# ============================================================

print("\n开始右相机标定...")

# 对右图独立执行同样的估计，K2、D2 属于右镜头，不能与左镜头参数混用。
rms_right, K2, D2, rvecs2, tvecs2 = cv2.calibrateCamera(
    objpoints,
    imgpoints_right,
    image_size,
    None,
    None
)

print("Right RMS =", rms_right)

print("\nK2 =")
print(K2)

print("\nD2 =")
print(D2)


# ============================================================
# 8. 双目标定
# ============================================================
#
# 单目标定已经得到：
#
# K1, D1
# K2, D2
#
# 现在求两个相机之间的：
#
# R : 旋转矩阵
# T : 平移向量
#
# ============================================================

# 迭代终止条件：达到最大 100 次迭代，或满足精度阈值 1e-6 时停止。
criteria = (
    cv2.TERM_CRITERIA_EPS
    + cv2.TERM_CRITERIA_MAX_ITER,
    100,
    1e-6
)

# 固定刚才分别求出的内参和畸变系数，双目标定阶段主要估计相机间的 R、T。
flags = cv2.CALIB_FIX_INTRINSIC


print("\n开始双目标定...")

# 位姿关系：X_right = R @ X_left + T，R/T 将左相机坐标转换到右相机坐标。
# stereo_rms 是双目标定的整体重投影 RMS，单位同样为像素。
# E 是本质矩阵，描述去除内参后的归一化坐标之间的极线约束；
# F 是基础矩阵，描述去畸变像素坐标之间的极线约束，不应直接用于原始畸变点。
(
    stereo_rms,
    K1,
    D1,
    K2,
    D2,
    R,
    T,
    E,
    F
) = cv2.stereoCalibrate(

    objpoints,

    imgpoints_left,
    imgpoints_right,

    K1,
    D1,

    K2,
    D2,

    image_size,

    criteria=criteria,

    flags=flags
)


print("\n================================")
print("Stereo calibration finished")
print("================================")

print("\nStereo RMS:")
print(stereo_rms)

print("\nRotation R:")
print(R)

print("\nTranslation T:")
print(T)

print("\nEssential matrix E:")
print(E)

print("\nFundamental matrix F:")
print(F)


# ============================================================
# 9. 计算双目基线
# ============================================================

# T 有三个分量；欧氏范数 sqrt(Tx²+Ty²+Tz²) 就是两相机光心间距离。
# 下方打印的 mm 只有在 SQUARE_SIZE 也以毫米填写时才成立。
baseline = np.linalg.norm(T)

print("\n============================")
print(f"Baseline = {baseline:.3f} mm")
print("============================")


# ============================================================
# 10. 双目立体校正
# ============================================================

# 立体校正使对应点尽量落在同一条极线上；水平双目对应相同的图像行。
# R1/R2：左右相机各自的校正旋转；P1/P2：校正后的 3×4 投影矩阵。
# Q：4×4 视差重投影矩阵，可配合 reprojectImageTo3D 将像素视差转换为三维点。
# roi1/roi2：左右校正图中有效像素区域的矩形 (x,y,width,height)。
# alpha=0：调整校正后的视野，尽量消除无效黑边，可能裁掉部分原始视野。
# 此函数只计算校正参数，尚未真正重采样图像。
(
    R1,
    R2,
    P1,
    P2,
    Q,
    roi1,
    roi2
) = cv2.stereoRectify(

    K1,
    D1,

    K2,
    D2,

    image_size,

    R,
    T,

    alpha=0
)


print("\nR1 =")
print(R1)

print("\nR2 =")
print(R2)

print("\nP1 =")
print(P1)

print("\nP2 =")
print(P2)

print("\nQ =")
print(Q)


# ============================================================
# 11. 创建矫正映射
# ============================================================

# 映射表记录“校正图中的像素应到原始图的哪个位置取样”。
# CV_32FC1 生成两张单通道浮点映射：map1 存源图 x 坐标，map2 存源图 y 坐标。
# 后续实际校正示例：
# rect_left = cv2.remap(left, map1_left, map2_left, cv2.INTER_LINEAR)
# 映射可以反复用于相同相机模式的帧，无需每帧重新计算。
map1_left, map2_left = cv2.initUndistortRectifyMap(
    K1,
    D1,
    R1,
    P1,
    image_size,
    cv2.CV_32FC1
)

map1_right, map2_right = cv2.initUndistortRectifyMap(
    K2,
    D2,
    R2,
    P2,
    image_size,
    cv2.CV_32FC1
)


# ============================================================
# 12. 保存标定结果
# ============================================================

# 将各数组按键名存入一个 NPZ 文件，后续可通过 np.load 读取，例如 data['K1']。
# 输出文件固定保存在脚本所在目录；重复运行会覆盖同名标定文件。
# 使用参数时保持左右顺序、分辨率和镜头设置与采集时一致。
# 当前保存项不包含各次棋盘位姿、有效 ROI 或 RMS；这些不会自动进入 NPZ。
np.savez(

    OUTPUT_FILE,

    K1=K1,
    D1=D1,

    K2=K2,
    D2=D2,

    R=R,
    T=T,

    E=E,
    F=F,

    R1=R1,
    R2=R2,

    P1=P1,
    P2=P2,

    Q=Q,

    map1_left=map1_left,
    map2_left=map2_left,

    map1_right=map1_right,
    map2_right=map2_right,

    image_size=np.array(image_size),

    square_size=SQUARE_SIZE,

    baseline=baseline
)

print("\n标定参数已保存：")
print(OUTPUT_FILE)
