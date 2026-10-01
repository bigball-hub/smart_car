
SQUARE_SIZE = 25.0
PATTERN_SIZE = (9, 6)
import numpy as np
# 共 9×6=54 个内角点，每点有 X、Y、Z 三个分量，数组形状为 (54, 3)。
objp = np.zeros(
    (PATTERN_SIZE[0] * PATTERN_SIZE[1], 3),
    np.float32
)

print(objp)
print(objp.shape)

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
print(objp)
