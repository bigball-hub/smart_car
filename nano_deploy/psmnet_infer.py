"""Run official PSMNet weights on an already rectified stereo pair."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from psmnet import PSMNet
from nano_compat import inference_context, load_checkpoint

ROOT = Path(__file__).resolve().parent


def load_weights(model, path):
    checkpoint = load_checkpoint(path)
    state = checkpoint.get("state_dict", checkpoint)
    converted = {}
    for key, value in state.items():
        key = (key[7:] if key.startswith("module.") else key)
        for i in range(1, 5):
            key = key.replace(f"feature_extraction.branch{i}.",
                              f"feature_extraction.branches.{i - 1}.")
        converted[key] = value
    # The original implementation generated disparity indices during forward.
    converted.setdefault("regression.disp", model.regression.disp)
    model.load_state_dict(converted, strict=True)


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def prepare_pair(left, right, scale):
    if left.shape != right.shape:
        raise ValueError("Left and right images must have identical dimensions")
    h, w = left.shape[:2]
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    ph, pw = max(256, (nh + 15) // 16 * 16), max(256, (nw + 15) // 16 * 16)
    tensors = []
    for image in (left, right):
        if (nh, nw) != (h, w):
            image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0)
        # Same top/right zero padding convention as the official image demo.
        tensors.append(F.pad(tensor, (0, pw - nw, ph - nh, 0)))
    return tensors, (nh, nw, ph - nh, nw / w)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, default=ROOT / "examples/left.png")
    parser.add_argument("--right", type=Path, default=ROOT / "examples/right.png")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/pretrained_model_KITTI2015.tar")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/psmnet")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--scale", type=float, default=1.0, help="Input scale in (0,1]; outputs restored to original pixels")
    parser.add_argument("--maxdisp", type=int, default=192)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--ground-truth", type=Path, help="Optional KITTI uint16 disparity PNG (value / 256)")
    args = parser.parse_args()
    if not 0 < args.scale <= 1 or args.maxdisp < 16 or args.maxdisp % 16:
        parser.error("scale must be in (0,1]; maxdisp must be a positive multiple of 16")
    if args.threads < 1 or args.repeats < 1:
        parser.error("threads and repeats must be positive")
    if not args.weights.is_file():
        parser.error(f"Pretrained weights missing: {args.weights}. See PSMNET_RUN.md.")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    device = "cpu" if device == "auto" else device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this Python environment; use CPU or install a CUDA PyTorch build")
    torch.set_num_threads(args.threads)
    left, right = read_image(args.left), read_image(args.right)
    tensors, (nh, nw, top, scale_x) = prepare_pair(left, right, args.scale)
    model = PSMNet(args.maxdisp, official=True)
    load_weights(model, args.weights)
    model = model.to(device).eval()
    tensors = [x.to(device) for x in tensors]
    print(f"Weights loaded strictly. Device: {device}; input: {tuple(tensors[0].shape)}", flush=True)
    times = []
    with inference_context():
        for i in range(args.repeats):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            prediction = model(*tensors)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            print(f"Inference {i + 1}: {times[-1]:.3f} s ({1 / times[-1]:.3f} FPS)", flush=True)
    disparity = prediction[0, 0, top:top + nh, :nw].cpu().numpy()
    h, w = left.shape[:2]
    disparity = cv2.resize(disparity, (w, h), interpolation=cv2.INTER_LINEAR) / scale_x
    if not np.isfinite(disparity).all():
        raise RuntimeError("Model returned non-finite disparity")
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "disparity.npy", disparity)
    encoded = np.clip(np.rint(disparity * 256), 0, 65535).astype(np.uint16)
    color = cv2.applyColorMap(np.clip(disparity / (args.maxdisp / scale_x) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    preview = np.vstack((left, color))
    for name, image in (("disparity_u16.png", encoded), ("disparity_color.png", color), ("preview.png", preview)):
        if not cv2.imwrite(str(args.output / name), image):
            raise OSError(f"Failed to save {name}")
    report = dict(device=device, torch_version=torch.__version__, weights=str(args.weights.resolve()),
                  left=str(args.left.resolve()), right=str(args.right.resolve()),
                  original_size=[w, h], scale=args.scale, maxdisp=args.maxdisp,
                  inference_seconds=times, mean_inference_fps=len(times) / sum(times),
                  disparity_unit="original-image pixels", disparity_min=float(disparity.min()),
                  disparity_max=float(disparity.max()),
                  note="Inference only, includes first run; no metric depth without camera calibration.")
    if args.ground_truth:
        gt = cv2.imread(str(args.ground_truth), cv2.IMREAD_UNCHANGED)
        if gt is None or gt.dtype != np.uint16 or gt.shape != disparity.shape:
            raise ValueError("Ground truth must be a same-size KITTI uint16 disparity PNG")
        gt = gt.astype(np.float32) / 256.0
        mask = gt > 0
        if not mask.any():
            raise ValueError("Ground truth has no valid pixels")
        errors = np.abs(disparity[mask] - gt[mask])
        report["valid_gt_pixels"] = int(mask.sum())
        report["epe_px"] = float(errors.mean())
        report["d1_percent"] = float(100 * np.mean((errors > 3) & (errors / gt[mask] > 0.05)))
        report["evaluation_note"] = "Single-pair diagnostic, may overlap checkpoint training data; not held-out accuracy."
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
