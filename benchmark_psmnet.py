"""Compare PSMNet processing speed on a saved, calibrated stereo pair."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from psmnet import PSMNet
from psmnet_camera import infer_pair, rectification
from psmnet_infer import ROOT, load_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--scale", type=float, default=1)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0 or not 0 < args.scale <= 1:
        parser.error("Invalid repeats, warmup or scale")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = args.device == "cuda"
    calibration = ROOT / "标定" / "stereo_calibration.npz"
    with np.load(calibration, allow_pickle=False) as data:
        width, height = map(int, data["image_size"])
    maps = rectification(calibration, width, height)
    pair = [cv2.imdecode(np.fromfile(ROOT / "标定" / "stereo_calib" / side / f"{side}_001.png",
                                   dtype=np.uint8), cv2.IMREAD_COLOR) for side in ("left", "right")]
    if any(image is None or image.shape[:2] != (height, width) for image in pair):
        raise ValueError("Invalid benchmark stereo pair")
    model = PSMNet(192, official=True)
    load_weights(model, ROOT / "weights/pretrained_model_KITTI2015.tar")
    model.to(args.device).eval()
    report = dict(device=args.device, torch=torch.__version__, scale=args.scale,
                  per_eye_size=[width, height], maxdisp=192, warmup=args.warmup,
                  note="Saved stereo pair. Includes remap/preprocessing/transfers/model/postprocessing; excludes camera and display.")
    if args.device == "cuda":
        report["gpu"] = torch.cuda.get_device_name(0)
    baseline = None
    for precision in (("fp32", "amp") if args.device == "cuda" else ("fp32",)):
        times = []
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for i in range(args.warmup + args.repeats):
            if args.device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            images = [cv2.remap(im, *m, cv2.INTER_LINEAR) for im, m in zip(pair, maps)]
            disparity, _ = infer_pair(model, args.device, *images, args.scale, precision)
            if args.device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if i >= args.warmup:
                times.append(elapsed)
        item = dict(mean_ms=1000 * float(np.mean(times)), fps=len(times) / sum(times),
                    measured_seconds=times, finite=bool(np.isfinite(disparity).all()))
        if args.device == "cuda":
            item["peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 1024 ** 2
        if baseline is None:
            baseline = disparity.copy()
        else:
            error = np.abs(disparity - baseline)
            item["difference_from_fp32_px"] = dict(mean=float(error.mean()), p95=float(np.percentile(error, 95)),
                                                   max=float(error.max()), fraction_over_1px=float(np.mean(error > 1)))
        report[precision] = item
        print(precision, json.dumps(item), flush=True)
    out = ROOT / "outputs" / f"benchmark_{args.device}_scale{args.scale:g}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
