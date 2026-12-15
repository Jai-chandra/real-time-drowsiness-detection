import argparse
import os
import sys
import cv2
import dlib
import imutils
from imutils import face_utils
from scipy.spatial import distance as dist

try:
    import winsound
except ImportError:
    winsound = None


def eye_aspect_ratio(eye):
    """Compute the Eye Aspect Ratio (EAR) from 6 eye landmark coordinates."""
    vertical_a = dist.euclidean(eye[1], eye[5])
    vertical_b = dist.euclidean(eye[2], eye[4])
    horizontal_c = dist.euclidean(eye[0], eye[3])
    return (vertical_a + vertical_b) / (2.0 * horizontal_c)


def trigger_alarm(frequency=2500, duration=1000):
    """Sound an alert beep on Windows, or fall back to terminal bell on other OS."""
    if winsound is not None:
        winsound.Beep(frequency, duration)
    else:
        print("\a", end="", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Real-Time Driver Drowsiness Detection")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--ear-thresh", type=float, default=0.30, help="EAR threshold for eye closure")
    parser.add_argument("--ear-frames", type=int, default=48, help="Consecutive frames to trigger alert")
    parser.add_argument(
        "--predictor",
        type=str,
        default="shape_predictor_68_face_landmarks.dat",
        help="Path to dlib 68-point facial landmark predictor",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.predictor):
        print(
            f"[ERROR] Landmark model '{args.predictor}' not found.\n"
            "Download 'shape_predictor_68_face_landmarks.dat' and place it in the project root."
        )
        sys.exit(1)

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(args.predictor)

    (l_start, l_end) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (r_start, r_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

    cam = cv2.VideoCapture(args.camera)
    if not cam.isOpened():
        print(f"[ERROR] Unable to open camera index {args.camera}.")
        sys.exit(1)

    closed_frames = 0
    print("[INFO] Starting drowsiness detection. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                print("[WARNING] Failed to grab frame from camera.")
                break

            frame = imutils.resize(frame, width=450)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = detector(gray, 0)

            for rect in rects:
                shape = predictor(gray, rect)
                shape = face_utils.shape_to_np(shape)

                left_eye = shape[l_start:l_end]
                right_eye = shape[r_start:r_end]
                ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0

                left_hull = cv2.convexHull(left_eye)
                right_hull = cv2.convexHull(right_eye)
                cv2.drawContours(frame, [left_hull], -1, (0, 0, 255), 1)
                cv2.drawContours(frame, [right_hull], -1, (0, 0, 255), 1)

                cv2.putText(
                    frame,
                    f"EAR: {ear:.2f}",
                    (310, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

                if ear < args.ear_thresh:
                    closed_frames += 1
                    if closed_frames >= args.ear_frames:
                        cv2.putText(
                            frame,
                            "DROWSINESS DETECTED",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2,
                        )
                        trigger_alarm()
                else:
                    closed_frames = 0

            cv2.imshow("Drowsiness Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
