# Jetson Orin Nano 部署包

包含两个独立程序：PSMNet 双目视差推理、巡线/PID 可视化。
不包含 STM32 通信。原项目文件未修改，本目录的复制版本做了 Nano 兼容处理。
本次目标设备已确认为 **Jetson Orin Nano**。JetPack 具体版本尚未提供，
因此本包不硬编码下载某一个 PyTorch wheel；先运行环境检查，再按对应 JetPack 安装。

## 目录

```text
nano_deploy/
├── run.sh                         # Linux 启动入口
├── check_env.py                    # 环境、参数和文件校验
├── line_follow.py                 # 巡线和 PID，不发送车辆指令
├── psmnet.py                      # 网络定义/摄像头入口
├── psmnet_camera.py               # 校正后摄像头推理
├── psmnet_infer.py                # 图片推理
├── nano_compat.py                 # 兼容旧版 Python/PyTorch
├── calibration/stereo_calibration.npz
├── weights/pretrained_model_KITTI2015.tar
├── examples/left.png              # 已校正的 KITTI 示例图片
├── examples/right.png
└── manifest.json                  # 打包时文件 SHA256
```

本包不包含 Windows 虚拟环境、桌面 CUDA wheel、完整训练集或标定采集图片。
包含的标定文件是打包时项目内的版本。相机安装姿态、焦距或分辨率改变后，应重新标定并替换它。
当前单眼 640×480，基线约 60.20 mm，棋盘格实际边长为 23.7 mm。

## 1. 拷贝和检查

将 `nano_deploy.zip` 拷到 Nano 后：

```bash
unzip nano_deploy.zip
cd nano_deploy
bash run.sh check
ls /dev/video*
```

脚本使用自身位置定位标定和权重。摄像头默认编号 0（通常对应 `/dev/video0`），
但应按本机枚举结果使用 `--camera-id 0`、`1` 等选择设备。
输入必须为一个 USB 设备输出的 1280×480 左右拼接画面，不是两台独立相机。

## 2. 环境依赖

巡线只需要 Python 3、NumPy、带 GUI 的 OpenCV。可优先使用 JetPack 系统包：

```bash
sudo apt update
sudo apt install python3-numpy python3-opencv v4l-utils unzip
python3 -c "import cv2,numpy; print(cv2.__version__,numpy.__version__)"
```

PSMNet 还需要与 **JetPack、Python 版本及 aarch64 架构匹配**的 NVIDIA Jetson PyTorch。
不要在 Nano 上安装本项目 Windows 的 `requirements-cuda.txt` 或复制 `.venv-cuda`。

- 本机目标是 Orin Nano，不要使用经典 Nano 的 JetPack 4 安装教程或旧版 wheel。
- 依据 `/etc/nv_tegra_release` 和 `python3 --version`，按 NVIDIA 官方说明选择对应 wheel。
- 本包移除了 Python 3.9 的 `removeprefix` 依赖，兼容没有 `inference_mode`、新版 `autocast`
  或 `weights_only` 参数的旧版 PyTorch。旧版加载器仅应用于随包的可信权重。
- 兼容适配不等于已在某一 JetPack 上实测；目标机器仍需检查 CUDA 和实际推理。

安装后确认：

```bash
python3 -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

官方资料：

- [JetPack 归档及设备支持](https://developer.nvidia.com/embedded/jetpack-archive)
- [NVIDIA PyTorch for Jetson 安装](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)
- [历史 Jetson PyTorch wheel](https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048)

## 3. 巡线

```bash
bash run.sh line --camera-id 0
# 纯 SSH，仅输出计算状态：
bash run.sh line --camera-id 0 --no-display --seconds 30
```

巡线从拼接图取左半幅，执行原有轨迹检测、PID 和速度计算，保留扫描点等可视化。
该程序当前不做双目校正，也不发送任何指令到小车。
按 `q`/Esc 退出；无图形窗口时用 Ctrl+C 或 `--seconds`。

## 4. PSMNet

先使用随包图片验证模型与依赖，不需要相机：

```bash
bash run.sh image --device cuda
```

图片示例本身已校正，不套用自有相机参数。输出到 `outputs/psmnet`。

然后测试摄像头：

```bash
bash run.sh psmnet --camera-id 0
# 纯 SSH：
bash run.sh psmnet --camera-id 0 --no-display --seconds 30
```

默认 CUDA、FP32、scale=0.5、最大视差 192，先应用本机标定再推理。
结果为像素视差，尚未显示米制距离。按 `q`/Esc 退出，`s` 保存结果。
如需测试混合精度，追加 `--precision amp`；不支持时使用 `fp32`。
Orin Nano 上也不要直接套用 RTX 4070 的帧率或 AMP 加速比例。
本包关闭了 cuDNN benchmark 搜索，以减少低内存设备启动时的临时内存压力。
PSMNet 较重，帧率取决于 Orin Nano 内存规格、功耗模式和输入规模，先做限时测试。
减小 `--maxdisp` 会改变近距离搜索能力，不应只为提升帧率随意调低。

## 5. 同时部署不等于同时采集

这两个程序共用同一个 USB 相机，当前为独立运行入口，**不要同时启动去抢占相机**。
将来若需要深度估计和巡线同步运行，应做一个统一采集主程序，把同一帧分发给两个算法。
本次只复制打包和适配，没有新增这种联合控制，也没有恢复 STM32 通信。

## 6. 验证范围

打包时验证 Python 语法、CLI 参数、标定文件与权重完整性，以及图片推理。
本地 Windows 验证不能代替 Nano 的 JetPack/CUDA、摄像头驱动、内存和性能实测。
在 SSH 中没有图形桌面时必须加 `--no-display`，否则 OpenCV 窗口可能无法启动。

权重来源：[PSMNet 作者项目](https://github.com/JiaRenChang/PSMNet)。
KITTI 图片仅作为运行样例，不是本机相机标定数据，也不代表比赛场景效果。
