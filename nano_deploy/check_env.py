"""Print environment and verify the package without opening a camera."""
from pathlib import Path
import hashlib
import json
import platform
import sys

root = Path(__file__).resolve().parent
print("Python:", sys.version)
print("Executable:", sys.executable)
print("Machine:", platform.machine())
release = Path("/etc/nv_tegra_release")
if release.exists():
    print("Jetson:", release.read_text().splitlines()[0])
for name in ("numpy", "cv2", "torch"):
    try:
        module = __import__(name)
        print(name, module.__version__)
        if name == "torch":
            available = module.cuda.is_available()
            print("CUDA:", available, "build:", module.version.cuda)
            if available:
                print("GPU:", module.cuda.get_device_name(0))
    except Exception as exc:
        print(name, "unavailable:", str(exc))
try:
    import numpy as np
    with np.load(str(root / "calibration/stereo_calibration.npz"), allow_pickle=False) as data:
        print("Per-eye size:", data["image_size"], "baseline (mm):", np.linalg.norm(data["T"]))
except Exception as exc:
    print("Calibration error:", exc)
manifest = root / "manifest.json"
if manifest.exists():
    failures = []
    for name, expected in json.loads(manifest.read_text(encoding="utf-8"))["sha256"].items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append(name)
    print("Package hashes:", "OK" if not failures else "changed/missing: " + ", ".join(failures))
