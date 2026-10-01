# PSMNet 图片推理

## 摄像头实时窗口

RTX 4070 加速入口：`run_psmnet_cuda.cmd --camera-id 1`。
项目内 CUDA 环境、混合精度选项和性能测试方法见 [CUDA 使用说明](CUDA_USAGE.md)。

摄像头入口现在默认加载项目目录的 `标定/stereo_calibration.npz`，并根据 `image_size`
设置单眼尺寸，先校正左右图再送入 PSMNet。尺寸和基线以启动日志及当前标定文件为准。
更新标定文件后需重启程序；启动日志会显示文件更新时间，便于确认加载的是新参数。
也可以从模型脚本启动：

```powershell
python psmnet.py --camera --camera-id 1 --scale 1 --vis-max-disp 128
```

窗口应显示 `RECTIFIED / DISPARITY ONLY`，输出仍为像素视差，尚未加入米制距离显示。
没有 `--camera` 时仍使用已校正的 KITTI 图片示例，不套用本机标定。

```powershell
python psmnet_camera.py --camera-id 1
```

默认请求 USB 相机输出 1280×480 左右拼接画面，每眼 640×480。
Windows 默认 DirectShow；打不开时尝试 `--camera-id 0`、`--camera-id 2` 或 `--backend msmf`。
默认按 0.5 倍输入推理，可用 `--scale 1` 提高输入分辨率，代价是更高耗时。
CPU 也能连续推理，但不保证实时帧率。CUDA 环境可加 `--device cuda`。

若视差图几乎全蓝，可用 `--vis-max-disp 128` 将伪彩色上限设为原图 128 像素。
该参数只修改显示，不改变模型输出，不保证预测准确。窗口显示当前颜色范围。
`--scale 1` 可避免半分辨率输入丢失细节，但会增加运算量。
按 s 保存的结果还包含 `raw_usb.png`（相同帧的原始拼接图）和 `settings.json`（参数及视差分位数），供排查使用。

三个可调整大小的窗口：

- `PSMNet Live input`：最新采集画面。
- `PSMNet Matched left-right`：最近一次预测所对应的左右图，与实时输入可能有时间差。
- `PSMNet Disparity`：预测视差，显示结果更新 FPS 和画面年龄 Age（从 read 返回开始计时，不含驱动内部缓存延迟）。

采集与推理解耦，待处理队列仅保留最新一帧。首个结果显示 FPS=0，第二个结果起按完成时间间隔统计。
按 `q`、Esc 或关闭任意窗口退出；按 `s` 保存最近一次完整推理对应的左右图、视差彩图和原始视差数组到 `outputs/camera/时间戳`。
加 `--seconds 15` 可限时运行。`--video` 可读取左右拼接录像循环测试，需设置对应的单眼 `--width` 和 `--height`。

只有显式传入 `--no-calibration` 时才跳过本机标定，此时窗口标记 `UNCALIBRATED / DEMO ONLY`。
该选项供已经校正的录像测试或未标定演示使用，不提供距离或避障控制信号。
完整标定流程见 [标定使用说明](标定/使用说明.md)。
可用 `--calibration calibration.npz` 加载其他标定：文件必须包含 `K1,D1,K2,D2,R,T,image_size`，
其中 `image_size` 为单眼 `[width,height]`，R/T 为从左相机到右相机的变换。不要填入未经验证的现成参数。
`--swap-lr` 在校正前交换左右输入，仅用于相机实际左右排列相反的情况。

已在本机使用作者的 KITTI2015 训练权重完成真实推理，不是随机权重演示。

## 运行

在此目录的 PowerShell 中运行：

```powershell
python psmnet.py
```

默认输入是 `training/image_2/000000_10.png` 和对应的 `image_3` 右图。
默认权重为 `weights/pretrained_model_KITTI2015.tar`，已下载，无需解压。
默认输出目录为 `outputs/psmnet`，再次运行会覆盖该目录中的同名结果。

快速测试（缩小输入，并将输出视差恢复成原图像素单位）：

```powershell
python psmnet.py --scale 0.5 --output outputs/psmnet_half
```

指定自己的**已经完成极线校正、同步拍摄**的左右图片：

```powershell
python psmnet.py --left left.png --right right.png --output outputs/my_pair
```

输出是像素视差，不是米制深度。错误的相机标定、上下错位、左右顺序错误不会被深度学习自动修复。
本次没有启用摄像头，也没有向控制板发送信号。

## 输出

- `preview.png`：上面为原始左图，下面为预测视差伪彩图。
- `disparity_color.png`：固定按搜索范围映射颜色；视差大通常对应更近。
- `disparity.npy`：float32 视差，单位为原图像素，计算时优先使用。
- `disparity_u16.png`：视差乘 256 的 uint16 PNG，超过编码范围时会截断。
- `report.json`：图片路径、设备、推理耗时和视差范围等信息。

## 已完成的本机验证（2026-09-27）

Python: `D:\anaconda_use\python.exe`；PyTorch: `2.11.0+cpu`。
设备管理工具检测到 RTX 4070 笔记本显卡，但此 Python 环境不能使用 CUDA。
未修改全局 PyTorch 安装。脚本支持 `--device cuda`，需在安装了 CUDA 版 PyTorch 的环境中使用。

| 输入 | CPU 单次推理时间 | 单次推理 FPS | 有效标注点平均绝对误差 |
| --- | --- | --- | --- |
| 0.5 倍缩放，补边至 624×256 | 1.927 秒 | 0.519 | 0.746 原图像素 |
| 原分辨率，补边至 1248×384 | 5.593 秒 | 0.179 | 0.300 原图像素 |

使用 4 个 CPU 线程；计时包含首次前向计算，不含加载、预处理、保存和相机采集。
这里只验证一对 KITTI training 图片，它可能出现在权重训练数据中，不能作为泛化能力或比赛场景精度的证明。

复现原分辨率检查：

```powershell
python psmnet.py --ground-truth training/disp_occ_0/000000_10.png --output outputs/psmnet_full
```

## 兼容处理与来源

`psmnet.py` 原有自适应池化版本继续作为 `PSMNet(maxdisp)` 的默认行为保留。
推理入口显式使用 `PSMNet(maxdisp, official=True)`：固定池化窗口、官方拼接通道顺序及 `align_corners=True`。
加载时映射 `module.` 和 `branch1..4` 名称，并严格检查参数；旧版 BN 的计数器由 PyTorch 兼容加载。
回归视差索引是确定性缓冲区，不需要训练权重。

- 官方项目及 MIT 许可证：https://github.com/JiaRenChang/PSMNet
- 权重（项目 README 中的 KITTI2015 链接）：https://drive.google.com/file/d/1pHWjmhKMG4ffCrpcsp_MTXMJXhgl3kF9/view
- 结构参考：https://github.com/JiaRenChang/PSMNet/blob/master/models/submodule.py

该权重偏向 KITTI 室外道路场景，本机比赛障碍物需要另行评估。
