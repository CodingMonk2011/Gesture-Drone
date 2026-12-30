
import cv2
import mediapipe as mp
import csv
import time

from pathlib import Path
import math


# Six gesture labels
GESTURES = {
    ord("1"): "OPEN_PALM",
    ord("2"): "CLOSED_FIST",
    ord("3"): "THUMBS_UP",
    ord("4"): "VICTORY",
    ord("5"): "POINTING",
    ord("6"): "PINCH"
}


def normalize_landmarks(hand, width, height):

    coordinates = []

    # Convert normalized MediaPipe coordinates to pixels
    for landmark in hand:

        x = landmark.x * width
        y = landmark.y * height
        z = landmark.z * width

        coordinates.append((x, y, z))

    # Use wrist as the origin
    wrist = coordinates[0]

    # Calculate hand scale using middle finger MCP
    middle_mcp = coordinates[9]

    scale = math.dist(wrist, middle_mcp)

    if scale < 1e-6:
        return None

    features = []

    # Normalize all 21 landmarks
    for x, y, z in coordinates:

        features.extend([
            (x - wrist[0]) / scale,
            (y - wrist[1]) / scale,
            (z - wrist[2]) / scale
        ])

    return features


def main():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Could not access webcam.")
        return

    model_path = Path("models/hand_landmarker.task")

    if not model_path.exists():
        camera.release()
        print("Hand landmark model not found.")
        return

    # Prepare dataset folder
    data_folder = Path("data")
    data_folder.mkdir(exist_ok=True)

    csv_path = data_folder / "gesture_data.csv"

    file_exists = csv_path.exists()

    fieldnames = ["label"] + [
        f"feature_{i}" for i in range(63)
    ]

    # MediaPipe initialization
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(model_path)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1
    )

    selected_gesture = None
    recording = False
    samples_saved = 0

    last_saved_time = 0
    last_timestamp = 0

    print("Gesture data collector started.")
    print("Press 1-6 to select a gesture.")
    print("Press R to start/stop recording.")
    print("Press Q to quit.")

    try:

        with open(
            csv_path,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            if not file_exists:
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

                        # Save samples every 0.12 seconds
                        if (
                            recording
                            and selected_gesture is not None
                            and features is not None
                            and current_time - last_saved_time >= 0.12
                        ):

                            writer.writerow([
                                selected_gesture
                            ] + features)

                            file.flush()

                            samples_saved += 1
                            last_saved_time = current_time

                    # Display information
                    cv2.putText(
                        frame,
                        f"Gesture: {selected_gesture}",
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Recording: {'ON' if recording else 'OFF'}",
                        (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0) if recording else (0, 0, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Hand detected: {hand_detected}",
                        (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Samples: {samples_saved}",
                        (10, 160),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        "1 Palm | 2 Fist | 3 Thumbs | 4 Victory",
                        (10, height - 55),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 255, 255),
                        1
                    )

                    cv2.putText(
                        frame,
                        "5 Pointing | 6 Pinch | R Record | Q Quit",
                        (10, height - 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 255, 255),
                        1
                    )

                    cv2.imshow(
                        "GestureDrone - Data Collection",
                        frame
                    )

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q"):
                        break

                    elif key == ord("r"):
                        recording = not recording
                        print(
                            "Recording:",
                            "ON" if recording else "OFF"
                        )

                    elif key in GESTURES:
                        selected_gesture = GESTURES[key]
                        recording = False

                        print(
                            "Selected gesture:",
                            selected_gestures
                        )

    finally:

        camera.release()
        cv2.destroyAllWindows()

    print(f"Total samples saved: {samples_saved}")
    print(f"Dataset saved to: {csv_path}")


if __name__ == "__main__":
    main()
