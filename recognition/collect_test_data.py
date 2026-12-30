
import cv2
import mediapipe as mp
import csv
import time
import math

from pathlib import Path


# Gesture selection keys
GESTURES = {
    ord("1"): "OPEN_PALM",
    ord("2"): "CLOSED_FIST",
    ord("3"): "THUMBS_UP",
    ord("4"): "VICTORY",
    ord("5"): "POINTING",
    ord("6"): "PINCH"
}

TARGET_SAMPLES = 100
SAMPLE_INTERVAL = 0.12

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
DATA_PATH = ROOT / "data" / "gesture_test_data.csv"


def normalize_landmarks(hand, width, height):

    coordinates = []

    # Use the same feature extraction as model training
    for landmark in hand:

        x = landmark.x * width
        y = landmark.y * height
        z = landmark.z * width

        coordinates.append((x, y, z))

    wrist = coordinates[0]
    middle_mcp = coordinates[9]

    scale = math.dist(wrist, middle_mcp)

    if scale < 1e-6:
        return None

    features = []

    for x, y, z in coordinates:

        features.extend([
            (x - wrist[0]) / scale,
            (y - wrist[1]) / scale,
            (z - wrist[2]) / scale
        ])

    return features


def main():

    # Check required model
    if not MODEL_PATH.exists():
        print("MediaPipe model not found:", MODEL_PATH)
        return

    # Protect an existing test dataset
    if DATA_PATH.exists():
        answer = input(
            "A test dataset already exists. Replace it? (y/n): "
        ).strip().lower()

        if answer != "y":
            print("Existing test dataset preserved.")
            return

    # Create data folder
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Initialize webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Could not access webcam.")
        return

    # Dataset columns
    fieldnames = ["label"] + [
        f"feature_{i}" for i in range(63)
    ]

    # Sample counters
    sample_counts = {
        gesture: 0 for gesture in GESTURES.values()
    }

    selected_gesture = None
    recording = False
    last_saved_time = 0
    last_timestamp = 0

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    total_target = TARGET_SAMPLES * len(GESTURES)

    print("\nNEW TEST DATA COLLECTION")
    print("Select a gesture with keys 1-6.")
    print("Press R to start/stop recording.")
    print("Press Q to quit.")
    print(f"Target: {TARGET_SAMPLES} samples per gesture.")

    try:

        with open(
            DATA_PATH,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)
            writer.writerow(fieldnames)

            with mp.tasks.vision.HandLandmarker.create_from_options(
                options
            ) as landmarker:

                while True:

                    success, frame = camera.read()

                    if not success:
                        print("Camera reading failed.")
                        break

                    frame = cv2.flip(frame, 1)

                    height, width, _ = frame.shape

                    rgb_frame = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb_frame
                    )

                    timestamp = time.monotonic_ns() // 1_000_000

                    timestamp = max(
                        timestamp,
                        last_timestamp + 1
                    )

                    last_timestamp = timestamp

                    results = landmarker.detect_for_video(
                        mp_image,
                        timestamp
                    )

                    hand_detected = False

                    if results.hand_landmarks:

                        hand = results.hand_landmarks[0]

                        features = normalize_landmarks(
                            hand,
                            width,
                            height
                        )

                        hand_detected = True
                        current_time = time.monotonic()

                        if (
                            recording
                            and selected_gesture is not None
                            and features is not None
                            and sample_counts[selected_gesture] < TARGET_SAMPLES
                            and current_time - last_saved_time >= SAMPLE_INTERVAL
                        ):

                            writer.writerow(
                                [selected_gesture] + features
                            )

                            file.flush()

                            sample_counts[selected_gesture] += 1
                            last_saved_time = current_time

                            # Automatically stop at the target
                            if sample_counts[selected_gesture] >= TARGET_SAMPLES:
                                recording = False
                                print(
                                    selected_gesture,
                                    "collection complete!"
                                )

                    # Count total samples
                    total_saved = sum(sample_counts.values())

                    # Display selected gesture
                    cv2.putText(
                        frame,
                        f"Gesture: {selected_gesture or 'NOT SELECTED'}",
                        (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 255),
                        2
                    )

                    # Display recording state
                    cv2.putText(
                        frame,
                        f"Recording: {'ON' if recording else 'OFF'}",
                        (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0) if recording else (0, 0, 255),
                        2
                    )

                    # Display hand detection
                    cv2.putText(
                        frame,
                        f"Hand detected: {hand_detected}",
                        (10, 105),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2
                    )

                    # Display total progress
                    cv2.putText(
                        frame,
                        f"Total: {total_saved}/{total_target}",
                        (10, 140),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

                    # Display individual counts
                    y_position = 180

                    for gesture, count in sample_counts.items():

                        cv2.putText(
                            frame,
                            f"{gesture}: {count}/{TARGET_SAMPLES}",
                            (10, y_position),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.48,
                            (255, 255, 255),
                            1
                        )

                        y_position += 25

                    cv2.putText(
                        frame,
                        "1 Palm | 2 Fist | 3 Thumbs | 4 Victory",
                        (10, height - 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1
                    )

                    cv2.putText(
                        frame,
                        "5 Pointing | 6 Pinch | R Record | Q Quit",
                        (10, height - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1
                    )

                    cv2.imshow(
                        "GestureDrone - Independent Test Collection",
                        frame
                    )

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q"):
                        break

                    elif key == ord("r"):

                        if selected_gesture is None:
                            print("Select a gesture first.")
                            continue

                        if sample_counts[selected_gesture] >= TARGET_SAMPLES:
                            print("This gesture already has 100 samples.")
                            continue

                        recording = not recording
                        last_saved_time = 0

                        print(
                            "Recording:",
                            "ON" if recording else "OFF",
                            "-", selected_gesture
                        )

                    elif key in GESTURES:

                        recording = False
                        selected_gesture = GESTURES[key]

                        print(
                            "Selected:",
                            selected_gesture,
                            f"({sample_counts[selected_gesture]}/{TARGET_SAMPLES})"
                        )

    finally:

        camera.release()
        cv2.destroyAllWindows()

    total_saved = sum(sample_counts.values())

    print("\nTEST DATA COLLECTION FINISHED")

    for gesture, count in sample_counts.items():
        print(f"{gesture}: {count}")

    print(f"Total samples: {total_saved}")
    print(f"Saved to: {DATA_PATH}")


if __name__ == "__main__":
    main()
