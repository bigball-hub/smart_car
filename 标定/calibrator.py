import cv2
from pathlib import Path
import numpy as np


def save_png(path, image):
    # OpenCV 的 imwrite 在当前 Windows 环境中不支持中文路径。
    ok, encoded = cv2.imencode(".png", image)
    if ok:
        encoded.tofile(str(path))
    return ok


cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

folder = Path(__file__).resolve().parent / "stereo_calib"
(folder / "left").mkdir(parents=True, exist_ok=True)
(folder / "right").mkdir(parents=True, exist_ok=True)
index = 1

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("读取失败")
            break

        if frame.shape[0:2] != (480, 1280):
            print("实际尺寸不符合要求：", frame.shape)
            break

        left = frame[:, :640]
        right = frame[:, 640:]

        cv2.imshow("Left | Right", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            # 跳过已有编号，避免再次运行时覆盖图片。
            while (folder / "left" / f"left_{index:03d}.png").exists() or (folder / "right" / f"right_{index:03d}.png").exists():
                index += 1
            ok_left = save_png(folder / "left" / f"left_{index:03d}.png", left)
            ok_right = save_png(folder / "right" / f"right_{index:03d}.png", right)
            print("保存成功" if ok_left and ok_right else "保存失败")
            index += 1

        elif key == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
