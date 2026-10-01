# PSMNet CUDA 加速

项目的 `.venv-cuda` 用于 CUDA 推理，基础 `D:\anaconda_use\python.exe` 当前仍是 CPU 版 PyTorch。
环境复用基础环境中的 NumPy、OpenCV 等依赖，仅在项目环境安装 CUDA 版 torch。
以后运行时必须选择项目环境的 Python，仅给原来的 CPU 版 Python 添加 `--device cuda` 不会启用 GPU。

## 启动

在项目根目录 PowerShell 运行：

```powershell
.\run_psmnet_cuda.cmd --camera-id 1
```

等价命令：

```powershell
.\.venv-cuda\Scripts\python.exe psmnet.py --camera --camera-id 1 --device cuda --precision amp --scale 1 --vis-max-disp 128
```

启动后检查终端：Python 路径应包含 `.venv-cuda`，设备应显示 `cuda`，精度为 `amp`，
GPU 名称应为 RTX 4070。视差窗口同时显示 `CUDA amp`。
如果使用 VS Code 的运行按钮，应将解释器切换为 `.venv-cuda\Scripts\python.exe`。

相机标定默认加载 `标定/stereo_calibration.npz`。按 `q` / Esc 或关闭窗口退出，按 `s` 保存结果。

## 加速方式和限制

- CUDA：把网络及输入张量放到显卡上计算。
- AMP：卷积使用混合精度，softmax 和视差加权求和保留 FP32，降低显存与计算开销。
- cuDNN benchmark：固定输入尺寸下选择较快的卷积实现；第一次推理包含搜索和初始化耗时，可能明显较慢。
- 队列只保留最新一帧，避免采集速度大于处理速度时积压旧图。

AMP 的结果不保证逐像素等于 FP32。要对照原精度，可运行：

```powershell
.\run_psmnet_cuda.cmd --precision fp32
```

要进一步降低处理量，可追加 `--scale 0.5`；这会损失部分细节，不是无代价加速。
`--maxdisp` 控制搜索范围，减小它可能漏掉近距离目标，因此默认仍保留 192。
摄像头帧率、USB 传输、CPU 校正和窗口显示也会限制最终帧率。

## 复现性能测试

2026-09-30 本机 RTX 4070 Laptop GPU、PyTorch 2.11.0+cu128 实测，预热 3 次后统计 10 次：

| 单眼输入 | CUDA FP32 | CUDA AMP |
| --- | ---: | ---: |
| 640×480（scale=1） | 4.77 FPS / 209 ms | 9.19 FPS / 109 ms |
| 320×240（scale=0.5，网络输入补边） | 16.68 FPS / 60 ms | 22.09 FPS / 45 ms |

这些是处理速度，不包含实际相机采集和窗口显示，不能保证实机达到相同 FPS。
通过摄像头程序的录像输入跑通连续 10 次推理（不显示窗口），全分辨率 AMP 稳定结果更新约 8.08 FPS。
尚未对实体 USB 相机和图形窗口组合测量。
全分辨率测试图上，AMP 相对 FP32 平均差 0.073 像素，95% 分位差 0.339 像素，
约 1.66% 像素差超过 1 像素，最大差 5.40 像素；只有单对图片，不代表整体精度。
首帧 cuDNN 搜索实测可能耗时约 14 秒，之后进入稳定处理。

```powershell
python benchmark_psmnet.py --device cpu --repeats 3 --warmup 1
.\.venv-cuda\Scripts\python.exe benchmark_psmnet.py --device cuda
```

测试使用 `标定/stereo_calib` 的第 001 对图片，默认原分辨率输入。
统计包含校正、预处理、显存传输、网络计算和结果回传，不含实际采集或窗口显示。
GPU 计时有同步，并单独预热；输出位于 `outputs/benchmark_*_scale*.json`。
混合精度与 FP32 的差异也保存到报告中，这不是相对于真实视差的精度评估。

## 重建环境

```powershell
python -m venv --system-site-packages .venv-cuda
.\.venv-cuda\Scripts\python.exe -m pip install --ignore-installed --no-deps -r requirements-cuda.txt
.\.venv-cuda\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

安装包约 2.75 GB。此方案依赖现有基础环境提供其他依赖，不是完全独立的便携环境。
CUDA 版 PyTorch 安装源和版本来自 [PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/#v2110)。
