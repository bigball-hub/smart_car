"""Copy deployment files and apply Nano-only compatibility edits to the copies."""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "nano_deploy"
OUT.mkdir(exist_ok=True)

for name in ("line_follow.py", "psmnet.py", "psmnet_camera.py", "psmnet_infer.py"):
    shutil.copy2(ROOT / name, OUT / name)
for source, target in (
    ("标定/stereo_calibration.npz", "calibration/stereo_calibration.npz"),
    ("weights/pretrained_model_KITTI2015.tar", "weights/pretrained_model_KITTI2015.tar"),
    ("training/image_2/000000_10.png", "examples/left.png"),
    ("training/image_3/000000_10.png", "examples/right.png"),
):
    dst = OUT / target
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / source, dst)


def edit(name, transform):
    path = OUT / name
    path.write_text(transform(path.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")


def line_follow(s):
    s = s.replace("import time", "import time\nimport argparse\nimport sys", 1)
    s = s.replace("CAMERA_ID = 1", "CAMERA_ID = 0", 1)
    s = s.replace("def main():", '''def main():
    parser = argparse.ArgumentParser(description="Nano line following (no vehicle communication)")
    parser.add_argument("--camera-id", type=int, default=CAMERA_ID)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--seconds", type=float, default=0)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 0:
        parser.error("seconds must be finite and non-negative")
    started = time.monotonic()
''', 1)
    s = s.replace("cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_DSHOW)",
                  'cap = cv2.VideoCapture(args.camera_id, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_V4L2)')
    s = s.replace('        print("摄像头打开失败")', '        cap.release()\n        print("摄像头打开失败")')
    s = s.replace("        while True:", "        while True:\n            if args.seconds and time.monotonic() - started >= args.seconds:\n                break", 1)
    s = s.replace('                print("Frame read failed")\n\n                continue', '                print("Frame read failed")\n\n                break')
    a = s.index("            cv2.imshow(")
    b = s.index("            # q / ESC", a)
    s = s[:a] + '''            key = -1
            if not args.no_display:
                cv2.imshow("Line Following", debug)
                cv2.imshow("Binary", binary)
                key = cv2.waitKey(1) & 0xFF
            else:
                print(status, flush=True)

''' + s[b:]
    s = s.replace("        cv2.destroyAllWindows()", "        if not args.no_display:\n            cv2.destroyAllWindows()")
    return s


edit("line_follow.py", line_follow)
edit("psmnet_camera.py", lambda s: s.replace('"标定"', '"calibration"')
     .replace("标定/stereo_calibration.npz", "calibration/stereo_calibration.npz")
     .replace("from psmnet import PSMNet", "from psmnet import PSMNet\nfrom nano_compat import inference_context, autocast_context")
     .replace('default=1)\n    parser.add_argument("--video"', 'default=0)\n    parser.add_argument("--video"', 1)
     .replace('This Python environment has no CUDA support. Try .venv-cuda/Scripts/python.exe', 'CUDA unavailable: install a Jetson PyTorch build matching your JetPack/Python')
     .replace('with torch.inference_mode(), torch.autocast(\n        device_type="cuda", dtype=torch.float16,\n        enabled=str(device).startswith("cuda") and precision == "amp"\n    ):', 'with inference_context(), autocast_context(device, precision):')
     .replace("torch.backends.cudnn.benchmark = True", "torch.backends.cudnn.benchmark = False"))
edit("psmnet_infer.py", lambda s: s.replace("from psmnet import PSMNet", "from psmnet import PSMNet\nfrom nano_compat import inference_context, load_checkpoint")
     .replace('torch.load(path, map_location="cpu", weights_only=True)', 'load_checkpoint(path)')
     .replace('key.removeprefix("module.")', '(key[7:] if key.startswith("module.") else key)')
     .replace("torch.inference_mode()", "inference_context()")
     .replace('"training/image_2/000000_10.png"', '"examples/left.png"')
     .replace('"training/image_3/000000_10.png"', '"examples/right.png"'))
print("Copied and adapted Nano deployment sources:", OUT)
