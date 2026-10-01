"""Live side-by-side USB stereo input for PSMNet; output is disparity, not metres."""
import argparse
import json
from collections import deque
from datetime import datetime
from pathlib import Path
import queue
import sys
import threading
import time

import cv2
import numpy as np
import torch

from psmnet import PSMNet
from psmnet_infer import ROOT, load_weights, prepare_pair


def put_latest(q, item):
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        q.put_nowait(item)


def rectification(path, width, height):
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as data:
        if tuple(data["image_size"].tolist()) != (width, height):
            raise ValueError("Calibration image_size must equal per-eye (width, height)")
        k1, d1, k2, d2, r, t = [data[key] for key in ("K1", "D1", "K2", "D2", "R", "T")]
    if not all(np.isfinite(value).all() for value in (k1, d1, k2, d2, r, t)):
        raise ValueError("Calibration contains non-finite values")
    r1, r2, p1, p2, *_ = cv2.stereoRectify(k1, d1, k2, d2, (width, height), r, t,
                                         flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    return (cv2.initUndistortRectifyMap(k1, d1, r1, p1, (width, height), cv2.CV_32FC1),
            cv2.initUndistortRectifyMap(k2, d2, r2, p2, (width, height), cv2.CV_32FC1))


def infer_pair(model, device, left, right, scale, precision="fp32"):
    tensors, (nh, nw, top, scale_x) = prepare_pair(left, right, scale)
    tensors = [t.to(device) for t in tensors]
    # AMP 只在 CUDA 上启用；卷积使用半精度，视差回归仍保留单精度。
    with torch.inference_mode(), torch.autocast(
        device_type="cuda", dtype=torch.float16,
        enabled=str(device).startswith("cuda") and precision == "amp"
    ):
        prediction = model(*tensors)
    disparity = prediction[0, 0, top:top + nh, :nw].float().cpu().numpy()
    h, w = left.shape[:2]
    disparity = cv2.resize(disparity, (w, h), interpolation=cv2.INTER_LINEAR) / scale_x
    if not np.isfinite(disparity).all():
        raise RuntimeError("Non-finite model output")
    return disparity, scale_x


def worker(model, device, args, maps, inputs, outputs, errors, stop):
    try:
        while not stop.is_set():
            try:
                frame, captured_at = inputs.get(timeout=0.1)
            except queue.Empty:
                continue
            started = time.perf_counter()
            left, right = frame[:, :args.width], frame[:, args.width:]
            if args.swap_lr:
                left, right = right, left
            if maps:
                left = cv2.remap(left, *maps[0], cv2.INTER_LINEAR)
                right = cv2.remap(right, *maps[1], cv2.INTER_LINEAR)
            disparity, scale_x = infer_pair(model, device, left, right, args.scale, args.precision)
            color_max = args.vis_max_disp or (args.maxdisp / scale_x)
            color = cv2.applyColorMap(np.clip(disparity / color_max * 255,
                                             0, 255).astype(np.uint8), cv2.COLORMAP_JET)
            ended = time.perf_counter()
            put_latest(outputs, dict(left=left, right=right, raw_usb=frame, disparity=disparity, color=color,
                                     color_max=color_max,
                                     captured_at=captured_at, completed_at=ended,
                                     process_s=ended - started))
    except Exception as exc:
        errors.put(exc)
        stop.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-id", type=int, default=1)
    parser.add_argument("--video", type=Path, help="Optional side-by-side recording for offline testing")
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf", "v4l2"), default="auto")
    parser.add_argument("--width", type=int, help="Per-eye width; defaults to calibration image_size")
    parser.add_argument("--height", type=int, help="Per-eye height; defaults to calibration image_size")
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/pretrained_model_KITTI2015.tar")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("fp32", "amp"), default="fp32",
                        help="CUDA amp 使用混合精度加速；fp32 为原始单精度")
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--maxdisp", type=int, default=192)
    parser.add_argument("--vis-max-disp", type=float, default=0,
                        help="Color scale upper bound in ORIGINAL image pixels; 0 uses search range. Display only.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--calibration", type=Path, default=ROOT / "标定" / "stereo_calibration.npz",
                        help="本机标定文件，默认加载项目内 标定/stereo_calibration.npz")
    parser.add_argument("--no-calibration", action="store_true",
                        help="仅用于已经校正的录像或未标定演示，明确跳过本机校正")
    parser.add_argument("--swap-lr", action="store_true")
    parser.add_argument("--seconds", type=float, default=0, help="0 means run until q/Esc/window close")
    parser.add_argument("--max-results", type=int, default=0)
    parser.add_argument("--no-display", action="store_true", help="For bounded smoke tests")
    args = parser.parse_args()
    if args.no_calibration:
        args.calibration = None
        args.width = 640 if args.width is None else args.width
        args.height = 480 if args.height is None else args.height
    else:
        if not args.calibration.is_file():
            parser.error(f"Missing calibration: {args.calibration}")
        with np.load(args.calibration, allow_pickle=False) as data:
            size = data["image_size"]
            if (size.shape != (2,) or not np.isfinite(size).all()
                    or np.any(size <= 0) or np.any(size != np.floor(size))):
                parser.error("Calibration image_size must be positive integers [width, height]")
            args.width = int(size[0]) if args.width is None else args.width
            args.height = int(size[1]) if args.height is None else args.height
            baseline = float(np.linalg.norm(data["T"]))
        print(f"Calibration: {args.calibration.resolve()} | per-eye: {tuple(size)} | baseline: {baseline:.3f} mm", flush=True)
        print(f"Calibration updated: {datetime.fromtimestamp(args.calibration.stat().st_mtime):%Y-%m-%d %H:%M:%S}", flush=True)
    if not 0 < args.scale <= 1 or args.maxdisp < 16 or args.maxdisp % 16:
        parser.error("scale must be in (0,1]; maxdisp must be a positive multiple of 16")
    if min(args.width, args.height, args.threads, args.camera_fps) < 1:
        parser.error("Dimensions, threads and camera-fps must be positive")
    if not np.isfinite(args.seconds) or args.seconds < 0 or args.max_results < 0:
        parser.error("seconds and max-results must be non-negative")
    if not np.isfinite(args.vis_max_disp) or args.vis_max_disp < 0:
        parser.error("vis-max-disp must be finite and non-negative")
    if args.no_display and not (args.seconds or args.max_results):
        parser.error("--no-display requires --seconds or --max-results")
    if not args.weights.is_file():
        parser.error(f"Missing weights: {args.weights}")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("This Python environment has no CUDA support. Try .venv-cuda/Scripts/python.exe")
    if args.precision == "amp" and device != "cuda":
        parser.error("--precision amp requires CUDA")
    torch.set_num_threads(args.threads)
    # 摄像头主线程与推理线程并行，限制 OpenCV 内部线程以减少 CPU 争用。
    cv2.setNumThreads(1)
    if device == "cuda":
        # 视频输入尺寸固定，让 cuDNN 为卷积选择更快的实现；首帧包含搜索开销。
        torch.backends.cudnn.benchmark = True
    maps = rectification(args.calibration, args.width, args.height)
    model = PSMNet(args.maxdisp, official=True)
    load_weights(model, args.weights)
    model.to(device).eval()
    print(f"Python: {sys.executable}", flush=True)
    print(f"Weights loaded. Device={device}, precision={args.precision}, scale={args.scale}", flush=True)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    status = "RECTIFIED / DISPARITY ONLY" if maps else "UNCALIBRATED / DEMO ONLY"
    print(status + "; q/Esc: quit, s: save latest matched result", flush=True)
    backend = args.backend
    if backend == "auto":
        backend = "dshow" if sys.platform == "win32" else "v4l2" if sys.platform.startswith("linux") else "auto"
    api = dict(auto=cv2.CAP_ANY, dshow=cv2.CAP_DSHOW, msmf=cv2.CAP_MSMF, v4l2=cv2.CAP_V4L2)[backend]
    cap = cv2.VideoCapture(str(args.video)) if args.video else cv2.VideoCapture(args.camera_id, api)
    stop = threading.Event()
    inputs, outputs, errors = queue.Queue(maxsize=1), queue.Queue(maxsize=1), queue.Queue()
    thread = None
    count, last, started = 0, None, time.perf_counter()
    intervals = deque(maxlen=30)
    previous_result = None
    names = ("PSMNet Live input", "PSMNet Matched left-right", "PSMNet Disparity")
    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open camera/video. Try --camera-id 0 or 2, or --backend msmf")
        if not args.video:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width * 2)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            cap.set(cv2.CAP_PROP_FPS, args.camera_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        thread = threading.Thread(target=worker, args=(model, device, args, maps, inputs, outputs, errors, stop), daemon=True)
        thread.start()
        if not args.no_display:
            for name in names:
                cv2.namedWindow(name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(name, 960 if name != names[2] else 640, 360 if name != names[2] else 480)
                cv2.imshow(name, np.zeros((args.height, args.width, 3), np.uint8))
        while True:
            if not errors.empty():
                raise errors.get_nowait()
            if args.seconds and time.perf_counter() - started >= args.seconds:
                break
            ret, frame = cap.read()
            if not ret:
                if args.video:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                if not ret:
                    raise RuntimeError("Camera/video frame read failed")
            captured_at = time.perf_counter()
            if frame.shape[:2] != (args.height, args.width * 2):
                raise ValueError(f"Expected {args.width * 2}x{args.height} side-by-side stream, got {frame.shape[1]}x{frame.shape[0]}")
            put_latest(inputs, (frame.copy(), captured_at))
            try:
                last = outputs.get_nowait()
                count += 1
                if previous_result is not None:
                    intervals.append(last["completed_at"] - previous_result)
                previous_result = last["completed_at"]
                fps = len(intervals) / sum(intervals) if intervals else 0.0
                print(f"Result {count}: processing={last['process_s']:.3f}s; result FPS={fps:.2f}", flush=True)
            except queue.Empty:
                pass
            key = -1
            if not args.no_display:
                live = frame.copy()
                cv2.putText(live, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                cv2.imshow(names[0], live)
                if last is not None:
                    fps = len(intervals) / sum(intervals) if intervals else 0.0
                    age = time.perf_counter() - last["captured_at"]
                    color = last["color"].copy()
                    cv2.putText(color, f"Result FPS: {fps:.2f} | Age: {age:.2f}s", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(color, f"{status} | {device.upper()} {args.precision}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                    cv2.putText(color, f"Color range: 0-{last['color_max']:.0f} px (NOT meters)",
                                (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                    cv2.imshow(names[1], np.hstack((last["left"], last["right"])))
                    cv2.imshow(names[2], color)
                key = cv2.waitKey(1) & 0xFF
                if any(cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1 for name in names):
                    break
            if key == ord("s") and last is not None:
                folder = ROOT / "outputs/camera" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                folder.mkdir(parents=True)
                for name in ("left", "right", "color", "raw_usb"):
                    if not cv2.imwrite(str(folder / f"{name}.png"), last[name]):
                        raise OSError(f"Failed to save {name}")
                np.save(folder / "disparity.npy", last["disparity"])
                metadata = dict(scale=args.scale, maxdisp=args.maxdisp, device=device, precision=args.precision,
                                swap_lr=args.swap_lr, calibration=str(args.calibration) if args.calibration else None,
                                color_max_original_px=last["color_max"],
                                process_s=last["process_s"],
                                disparity_percentiles_px=np.percentile(last["disparity"], [0, 10, 50, 90, 100]).tolist())
                (folder / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                print(f"Saved matched pair and disparity: {folder}", flush=True)
            if key in (ord("q"), 27) or (args.max_results and count >= args.max_results):
                break
            if args.video:
                time.sleep(1 / args.camera_fps)
    finally:
        stop.set()
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        if thread is not None:
            thread.join(timeout=5)
        print(f"Camera released. Completed results: {count}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped by user")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
