import torch
import torch.nn as nn
import torch.nn.functional as F


def convbn(in_planes, out_planes, kernel_size, stride, pad, dilation):
    """构建"二维卷积 + 批归一化"模块, 不包含激活函数.

    参数:
        in_planes / out_planes: 输入 / 输出特征图的通道数.
        kernel_size: 卷积核大小.
        stride: 卷积步长, 通常用 2 实现空间下采样.
        pad: 普通卷积使用的填充大小.
        dilation: 空洞率, 增大时可扩大感受野.
    """
    return nn.Sequential(
        nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            # 本文件使用 3×3 卷积; 空洞卷积填充 dilation 可在步长为 1 时保持高宽.
            padding=dilation if dilation > 1 else pad,
            dilation=dilation,
            bias=False,  # 后接批归一化, 卷积层无需额外的偏置参数.
        ),
        # 对各通道进行批归一化, 帮助稳定训练.
        nn.BatchNorm2d(out_planes),
    )


class BasicBlock(nn.Module):
    """由两个 3×3 卷积构成的残差块, 输出为主分支与捷径分支之和."""

    expansion = 1  # 通道扩展倍数: 该残差块的输出通道数等于 planes.

    def __init__(self, inplanes, planes, stride, downsample, pad, dilation):
        """初始化残差块.

        inplanes / planes: 输入 / 输出通道数.
        stride: 第一个卷积的步长, 控制主分支是否下采样.
        downsample: 可选的捷径变换模块, 用于对齐通道数和空间尺寸;
            尺寸不匹配时需由调用方传入, 常用 1×1 卷积加批归一化.
        pad / dilation: 卷积填充大小和空洞率.
        """
        super(BasicBlock, self).__init__()
        # 主分支第一层: 卷积 → 批归一化 → ReLU 激活.
        self.conv1 = nn.Sequential(
            convbn(inplanes, planes, 3, stride, pad, dilation),
            nn.ReLU(inplace=True),
        )
        # 第二层步长固定为 1, 不再下采样, 也不在此处添加激活函数.
        self.conv2 = convbn(planes, planes, 3, 1, pad, dilation)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        """输入 x 的形状为 [批大小, 通道数, 高, 宽]."""
        # 主分支提取特征, 保留原始 x 供捷径分支使用.
        out = self.conv1(x)
        out = self.conv2(out)
        if self.downsample is not None:
            # 对齐捷径与主分支的形状, 使它们能够逐元素相加.
            x = self.downsample(x)
        # 残差连接: 输出 F(x) + x(有变换时为 F(x) + downsample(x)).
        out += x
        # 此实现相加后直接返回, 不额外使用 ReLU.
        return out


def build_cost_volume(refimg_fea, targetimg_fea, maxdisp):
    """拼接左右特征, 构建形状为 [B, 2C, maxdisp // 4, H, W] 的代价体.

    refimg_fea 为左图特征, targetimg_fea 为右图特征.
    B 为批大小, C 为单侧特征通道数, H 和 W 为特征图的高和宽.
    输入特征应具有相同形状, 数据类型和设备, 且来自原图的 1/4 尺度.
    maxdisp 为原图尺度的最大视差, 必须是大于等于 4 的整数.
    此处只拼接特征, 不直接计算相似度, 由后续网络学习匹配代价.
    """
    # 检查视差参数; bool 是 int 的子类, 需要单独排除 True 和 False.
    if not isinstance(maxdisp, int) or isinstance(maxdisp, bool) or maxdisp < 4:
        # 非法参数直接报错, 避免创建空的视差维度或使用非整数尺寸.
        raise ValueError("maxdisp must be an integer >= 4")
    # 左右特征必须都是四维张量, 且批大小, 通道数, 高和宽完全相同.
    if refimg_fea.ndim != 4 or refimg_fea.shape != targetimg_fea.shape:
        # 形状不一致时无法按当前切片规则拼接, 因此给出明确错误.
        raise ValueError("features must have matching [B, C, H, W] shapes")
    # 检查左右特征是否位于同一设备, 并使用相同的数据类型.
    if refimg_fea.device != targetimg_fea.device or refimg_fea.dtype != targetimg_fea.dtype:
        # 拒绝隐式的设备迁移或类型转换, 由调用方先统一输入.
        raise ValueError("features must have the same device and dtype")

    # 从左图特征的 [B, C, H, W] 形状中取出各维度大小.
    batch, channels, height, width = refimg_fea.shape
    # 特征图缩小为原图的 1/4, 视差档数也除以 4; // 表示向下取整.
    # 例如 maxdisp=192 时得到 48 档, 特征尺度视差为 0 到 47.
    disparity_levels = maxdisp // 4
    # 创建全零代价体 [B, 2C, D, H, W], 前 C 个通道放左特征, 后 C 个放右特征.
    # new_zeros 沿用左特征的设备和数据类型, 未填充的无效匹配区域保持为零.
    cost = refimg_fea.new_zeros(batch, channels * 2, disparity_levels, height, width)
    # 逐个遍历特征尺度视差 d; d >= W 时无有效匹配, 无需填充对应切片.
    for disparity in range(min(disparity_levels, width)):
        # 正视差时, 左图位置 x 对应右图位置 x - d, 只有 x >= d 的区域有效.
        if disparity > 0:
            # 固定视差维为 d, 将左特征的 [d:W] 写入前 C 个通道的 [d:W].
            # 两侧切片形状均为 [B, C, H, W-d], 最左侧 d 列仍为零.
            cost[:, :channels, disparity, :, disparity:] = refimg_fea[:, :, :, disparity:]
            # 将右特征的 [0:W-d] 写入后 C 个通道的 [d:W], 完成错位对齐.
            # :-disparity 表示去掉末尾 d 列, 例如 d=2 时左图第 2 列配右图第 0 列.
            cost[:, channels:, disparity, :, disparity:] = targetimg_fea[:, :, :, :-disparity]
        # 零视差时左右特征按相同列对齐; 单独处理也避免 :-0 得到空切片.
        else:
            # 将完整左特征写入零视差切片的前 C 个通道.
            cost[:, :channels, disparity, :, :] = refimg_fea
            # 将完整右特征写入零视差切片的后 C 个通道.
            cost[:, channels:, disparity, :, :] = targetimg_fea
    # 保证返回张量的内存布局连续, 形状仍为 [B, 2C, D, H, W], 保留梯度传播路径.
    return cost.contiguous()


def compute_matching_cost(model, refimg_fea, targetimg_fea, left):
    """聚合代价体并恢复原图尺寸, 返回 [B, maxdisp, H, W] 的匹配代价.

    model 需提供 maxdisp 和 aggregate_costs 方法, 如下方的 PSMNet.
    left 为形状 [B, C, H, W] 的左图, 用于确定输出尺寸.
    可在模型的 forward 中调用 compute_matching_cost(self, refimg_fea, targetimg_fea, left).
    返回值尚未经过 softmax 和视差回归, 不是最终的视差图.
    """
    cost = build_cost_volume(refimg_fea, targetimg_fea, model.maxdisp)

    # 沙漏模块返回多个中间特征, 统一由模型处理跨层连接和三级分类.
    cost = model.aggregate_costs(cost)[-1]
    # 三线性插值同时恢复视差维度和图像高宽, 替代旧版 F.upsample.
    cost = F.interpolate(
        cost,
        size=(model.maxdisp, left.size(2), left.size(3)),
        mode="trilinear",
        align_corners=model.official,
    )
    return cost.squeeze(1)


def convbn_3d(in_planes, out_planes, kernel_size, stride, pad):
    """构建 3D 卷积和批归一化, 处理 [B, C, D, H, W] 代价体."""
    return nn.Sequential(
        nn.Conv3d(in_planes, out_planes, kernel_size, stride, pad, bias=False),
        nn.BatchNorm3d(out_planes),
    )


class feature_extraction(nn.Module):
    """提取 1/4 尺度的 32 通道特征, 融合残差特征和空间金字塔信息."""

    def __init__(self, official=False):
        super().__init__()
        self.official = official
        self.inplanes = 32
        self.firstconv = nn.Sequential(
            convbn(3, 32, 3, 2, 1, 1), nn.ReLU(inplace=True),
            convbn(32, 32, 3, 1, 1, 1), nn.ReLU(inplace=True),
            convbn(32, 32, 3, 1, 1, 1), nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(32, 3, 1, 1)
        self.layer2 = self._make_layer(64, 16, 2, 1)
        self.layer3 = self._make_layer(128, 3, 1, 1)
        self.layer4 = self._make_layer(128, 3, 1, 2)
        # 自适应池化让小图也能使用空间金字塔, 输出尺度分别为 1, 2, 4, 8.
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(size),
                convbn(128, 32, 1, 1, 0, 1),
                nn.ReLU(inplace=True),
            )
            for size in (1, 2, 4, 8)
        ])
        if official:
            # 官方权重使用固定窗口池化，而非自适应池化。
            for branch, size in zip(self.branches, (64, 32, 16, 8)):
                branch[0] = nn.AvgPool2d(size, stride=size)
        self.lastconv = nn.Sequential(
            convbn(320, 128, 3, 1, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 32, 1, bias=False),
        )

    def _make_layer(self, planes, blocks, stride, dilation):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [BasicBlock(self.inplanes, planes, stride, downsample, 1, dilation)]
        self.inplanes = planes
        layers.extend(BasicBlock(planes, planes, 1, None, 1, dilation) for _ in range(blocks - 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.layer1(self.firstconv(x))
        raw = self.layer2(x)
        skip = self.layer4(self.layer3(raw))
        pooled = [
            F.interpolate(branch(skip), size=skip.shape[-2:], mode="bilinear", align_corners=self.official)
            for branch in self.branches
        ]
        # 官方 lastconv 的权重对应 branch4、3、2、1 的通道顺序。
        return self.lastconv(torch.cat([raw, skip, *(pooled[::-1] if self.official else pooled)], dim=1))


class hourglass(nn.Module):
    """两次下采样和上采样的 3D 沙漏, 返回输出及跨沙漏连接特征."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Sequential(convbn_3d(channels, channels * 2, 3, 2, 1), nn.ReLU(inplace=True))
        self.conv2 = convbn_3d(channels * 2, channels * 2, 3, 1, 1)
        self.conv3 = nn.Sequential(convbn_3d(channels * 2, channels * 2, 3, 2, 1), nn.ReLU(inplace=True))
        self.conv4 = nn.Sequential(convbn_3d(channels * 2, channels * 2, 3, 1, 1), nn.ReLU(inplace=True))
        self.conv5 = nn.Sequential(
            nn.ConvTranspose3d(channels * 2, channels * 2, 3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm3d(channels * 2),
        )
        self.conv6 = nn.Sequential(
            nn.ConvTranspose3d(channels * 2, channels, 3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm3d(channels),
        )

    @staticmethod
    def _match_size(x, reference):
        # 奇数尺寸下反卷积可能多出一格, 在相加前对齐 D, H, W.
        if x.shape[-3:] != reference.shape[-3:]:
            x = F.interpolate(x, size=reference.shape[-3:], mode="trilinear", align_corners=False)
        return x

    def forward(self, x, presqu=None, postsqu=None):
        pre = self.conv2(self.conv1(x))
        pre = F.relu(pre if postsqu is None else pre + postsqu, inplace=False)
        out = self.conv4(self.conv3(pre))
        skip = pre if presqu is None else presqu
        post = F.relu(self._match_size(self.conv5(out), skip) + skip, inplace=False)
        out = self._match_size(self.conv6(post), x)
        return out, pre, post


class disparityregression(nn.Module):
    """对视差概率求加权平均, 输出 [B, 1, H, W]."""

    def __init__(self, maxdisp):
        super().__init__()
        if not isinstance(maxdisp, int) or isinstance(maxdisp, bool) or maxdisp < 1:
            raise ValueError("maxdisp must be a positive integer")
        # 注册为缓冲区, 随模型迁移设备, 不依赖 numpy 或强制使用 CUDA.
        self.register_buffer("disp", torch.arange(maxdisp, dtype=torch.float32).view(1, maxdisp, 1, 1))

    def forward(self, x):
        if x.ndim != 4 or x.size(1) != self.disp.size(1):
            raise ValueError("probabilities must have shape [B, maxdisp, H, W]")
        return torch.sum(x * self.disp.to(device=x.device, dtype=x.dtype), dim=1, keepdim=True)


class PSMNet(nn.Module):
    """三级沙漏立体匹配网络, 训练返回三个预测, 推理返回最终预测."""

    def __init__(self, maxdisp, official=False):
        super().__init__()
        if not isinstance(maxdisp, int) or isinstance(maxdisp, bool) or maxdisp < 4:
            raise ValueError("maxdisp must be an integer >= 4")
        self.maxdisp = maxdisp
        self.official = official
        self.feature_extraction = feature_extraction(official=official)
        self.dres0 = nn.Sequential(
            convbn_3d(64, 32, 3, 1, 1), nn.ReLU(inplace=True),
            convbn_3d(32, 32, 3, 1, 1), nn.ReLU(inplace=True),
        )
        self.dres1 = nn.Sequential(
            convbn_3d(32, 32, 3, 1, 1), nn.ReLU(inplace=True),
            convbn_3d(32, 32, 3, 1, 1),
        )
        self.dres2 = hourglass(32)
        self.dres3 = hourglass(32)
        self.dres4 = hourglass(32)
        self.classif1 = self._classifier()
        self.classif2 = self._classifier()
        self.classif3 = self._classifier()
        self.regression = disparityregression(maxdisp)

    @staticmethod
    def _classifier():
        return nn.Sequential(
            convbn_3d(32, 32, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv3d(32, 1, 3, padding=1, bias=False),
        )

    def aggregate_costs(self, cost):
        """聚合三级沙漏特征, 返回逐级累加的三个分类体."""
        cost0 = self.dres0(cost)
        cost0 = self.dres1(cost0) + cost0
        out1, pre1, post1 = self.dres2(cost0)
        out1 = out1 + cost0
        out2, _, post2 = self.dres3(out1, pre1, post1)
        out2 = out2 + cost0
        out3, _, _ = self.dres4(out2, pre1, post2)
        out3 = out3 + cost0
        cost1 = self.classif1(out1)
        cost2 = self.classif2(out2) + cost1
        cost3 = self.classif3(out3) + cost2
        return cost1, cost2, cost3

    def _predict(self, cost, size):
        cost = F.interpolate(cost, size=(self.maxdisp, *size), mode="trilinear", align_corners=self.official)
        # 显式沿视差维归一化, 每个像素得到一个视差概率分布.
        # 混合精度时以 FP32 计算概率和加权视差，减少半精度累加误差。
        logits = cost.squeeze(1)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        probabilities = F.softmax(logits, dim=1)
        return self.regression(probabilities)

    def forward(self, left, right):
        if left.ndim != 4 or left.shape != right.shape or left.size(1) != 3:
            raise ValueError("left and right must have matching [B, 3, H, W] shapes")
        if left.device != right.device or left.dtype != right.dtype:
            raise ValueError("left and right must have the same device and dtype")
        if self.official and (min(left.shape[-2:]) < 256 or
                              any(n % 16 for n in left.shape[-2:]) or self.maxdisp % 16):
            raise ValueError("official mode requires H,W >= 256 and H,W,maxdisp divisible by 16")
        # 合并左右图提取特征, 共享权重, 同时保证单对图像训练时池化 BN 有两个样本.
        features = self.feature_extraction(torch.cat([left, right], dim=0))
        refimg_fea, targetimg_fea = features.chunk(2, dim=0)
        cost = build_cost_volume(refimg_fea, targetimg_fea, self.maxdisp)
        costs = self.aggregate_costs(cost)
        if self.training:
            return tuple(self._predict(item, left.shape[-2:]) for item in costs)
        return self._predict(costs[-1], left.shape[-2:])


def psmnet_loss(outputs, disp_true, mask):
    """按 0.5, 0.7, 1.0 加权三级 Smooth L1 损失, 仅使用有效视差像素.

    disp_true 和布尔 mask 的形状为 [B, H, W], outputs 来自训练模式的 PSMNet.
    """
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 3:
        raise ValueError("outputs must contain three training predictions")
    if disp_true.ndim != 3 or mask.shape != disp_true.shape or mask.dtype != torch.bool:
        raise ValueError("target and boolean mask must have matching [B, H, W] shapes")
    losses = []
    for weight, output in zip((0.5, 0.7, 1.0), outputs):
        if output.ndim != 4 or output.size(1) != 1 or output.squeeze(1).shape != disp_true.shape:
            raise ValueError("each prediction must have shape [B, 1, H, W]")
        prediction = output.squeeze(1)[mask]
        # 空掩码返回可反向传播的零损失, 避免对空张量求均值产生 NaN.
        loss = F.smooth_l1_loss(prediction, disp_true[mask], reduction="mean") if prediction.numel() else prediction.sum()
        losses.append(weight * loss)
    return sum(losses)


if __name__ == "__main__":
    import sys
    # 相机内外参用于输入校正，不替换网络训练权重。
    # python psmnet.py --camera --camera-id 1：使用本机标定进行摄像头推理。
    if "--camera" in sys.argv:
        sys.argv.remove("--camera")
        from psmnet_camera import main
    else:
        # KITTI 图片本身已经校正，默认图片示例不应套用本机相机的参数。
        from psmnet_infer import main
    main()


