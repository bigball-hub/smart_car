"""Pure-vision line-following controller for the STM32 car."""
import argparse
import time

import cv2
import serial

import vision_line_track as vision
from sender import send_command

MOTOR_PORT = "COM9"
BAUD_RATE = 115200
CAMERA_ID = vision.CAMERA_ID

FORWARD_SPEED_MPS = 0.1
CONTROL_PERIOD_S = 0.05


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-vision line-following controller")
    parser.add_argument("--motor-port", default=MOTOR_PORT, help="STM32 motor-control serial port")
    parser.add_argument("--camera", type=int, default=CAMERA_ID, help="Camera index")
    args = parser.parse_args()

    vision_pid = vision.PIDController(
        vision.KP, vision.KI, vision.KD, vision.MAX_STEER
    )
    gate = vision.InertiaGate()
    last_vision_time = time.monotonic()

    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, vision.CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, vision.CAMERA_HEIGHT)
    if not camera.isOpened():
        raise RuntimeError(f"Unable to open camera {args.camera}")

    try:
        with serial.Serial(
            args.motor_port, BAUD_RATE, timeout=0.02, write_timeout=0.2
        ) as motor:
            print(f"Motor port: {args.motor_port}; camera: {args.camera}")
            print("Pure-vision line following. Press q or Esc to stop and exit.")
            try:
                while True:
                    loop_start = time.monotonic()
                    ret, frame = camera.read()
                    result = None
                    preview = None
                    if ret:
                        result, debug, binary, eye, _diag = vision.detect_best_line(frame)
                        preview = debug.copy() if debug is not None else frame.copy()

                    if result is not None:
                        now = time.monotonic()
                        dt = max(now - last_vision_time, 1e-3)
                        last_vision_time = now
                        steer = vision_pid.update(result["error"], dt)
                        steer *= vision.STEER_SIGN
                        steer = max(-vision.MAX_STEER, min(vision.MAX_STEER, steer))
                        linear_x_mps = FORWARD_SPEED_MPS
                        gate.update(steer, linear_x_mps)
                        try:
                            angular_z_radps = vision.steer_to_angular_velocity(
                                steer, linear_speed_mps=linear_x_mps
                            )
                        except ValueError as exc:
                            linear_x_mps = 0.0
                            angular_z_radps = 0.0
                            mode = f"Invalid steering command; stopped: {exc}"
                        else:
                            eye_label = "L" if eye == "left" else "R"
                            mode = f"Vision[{eye_label}] e={result['error']:+.2f} steer={steer:+.0f}"
                    else:
                        gate.tick_lost()
                        steer = gate.inertia_steer()
                        linear_x_mps = gate.inertia_speed()
                        try:
                            angular_z_radps = vision.steer_to_angular_velocity(
                                steer, linear_speed_mps=linear_x_mps
                            )
                        except ValueError:
                            linear_x_mps = 0.0
                            angular_z_radps = 0.0
                        mode = f"SEARCH steer={steer:+.0f} v={linear_x_mps:.2f}"

                    differential = result is None
                    send_command(
                        motor,
                        linear_x_mps=linear_x_mps,
                        angular_z_radps=angular_z_radps,
                        differential=differential,
                    )
                    print(
                        f"mode={mode}, control={'DIFF' if differential else 'ACKERMANN'}, "
                        f"v={linear_x_mps:.2f} m/s, w={angular_z_radps:+.3f} rad/s"
                    )

                    if preview is None:
                        preview = frame.copy() if ret else None
                    if preview is not None:
                        cv2.putText(
                            preview, mode, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0) if result is not None else (0, 0, 255),
                            2, cv2.LINE_AA,
                        )
                        cv2.imshow("Pure Vision Controller", preview)

                    elapsed = time.monotonic() - loop_start
                    time.sleep(max(0.0, CONTROL_PERIOD_S - elapsed))
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
            except KeyboardInterrupt:
                print("\nCtrl+C received; stopping the car.")
            finally:
                send_command(motor, linear_x_mps=0.0, angular_z_radps=0.0)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
