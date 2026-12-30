
import cv2
import mediapipe as mp

from recognition.landmarks import extract_landmarks
from recognition.geometry import get_landmark_distance
from recognition.gestures import recognize_gesture
from recognition.movement_detection import MovementDetector

from control.command_processor import CommandProcessor
from control.safety_checks import SafetyChecks

def main():

    # 1. Initialize webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Could not access webcam.")
        return

    # 2. Initialize movement detector
    movement_detector = MovementDetector(
    threshold=0.025,
    history_size=8
)
    command_processor = CommandProcessor()
    safety_checks = SafetyChecks()  
    # 3. Initialize MediaPipe
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path="models/hand_landmarker.task"
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    print("Hand tracking initialized. Press Q to quit.")

    # 4. Start hand tracking
    with mp.tasks.vision.HandLandmarker.create_from_options(
        options
    ) as landmarker:

        while True:

            success, frame = camera.read()

            if not success:
                print("Error reading camera.")
                break

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = int(
                cv2.getTickCount() * 1000 / cv2.getTickFrequency()
            )

            start_time = cv2.getTickCount()

            results = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            end_time = cv2.getTickCount()

            processing_time = (
                (end_time - start_time)
                / cv2.getTickFrequency()
            ) * 1000

            fps = (
                1000 / processing_time
                if processing_time > 0
                else 0
            )

            # 5. Process hand landmarks
            if results.hand_landmarks:

                height, width, _ = frame.shape

                connections = (
                    mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
                )

                for hand in results.hand_landmarks:

                    landmarks = extract_landmarks(hand)

                    # Detect hand movement
                    movement = movement_detector.detect_movement(
                        landmarks
                    )

                    cv2.putText(
                        frame,
                        f"Movement: {movement}",
                        (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 0),
                        2
                    )

                    # Recognize gesture
                    gesture = recognize_gesture(landmarks)

                    # Process gesture and movement together
                    command = command_processor.process(
                        gesture,
                        movement
                    )
                    command = safety_checks.validate(command)

                    # Display the virtual command
                    cv2.putText(
                        frame,
                        f"Virtual Command: {command['command']}",
                        (10, 180),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Gesture: {gesture}",
                        (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2
                    )

                    # Calculate thumb-to-index distance
                    pinch_distance = get_landmark_distance(
                        landmarks,
                        4,
                        8
                    )

                    cv2.putText(
                        frame,
                        f"Pinch Distance: {pinch_distance:.3f}",
                        (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2
                    )

                    # Convert landmarks to pixel coordinates
                    points = []

                    for landmark in hand:
                        x = int(landmark.x * width)
                        y = int(landmark.y * height)
                        points.append((x, y))

                    # Draw hand connections
                    for connection in connections:

                        start = points[connection.start]
                        end = points[connection.end]

                        cv2.line(
                            frame,
                            start,
                            end,
                            (255, 255, 255),
                            2
                        )

                    # Draw landmark points
                    for point in points:

                        cv2.circle(
                            frame,
                            point,
                            5,
                            (0, 255, 0),
                            -1
                        )

            else:
                cv2.putText(
                    frame,
                    "No hand detected",
                    (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            # 6. Display performance
            cv2.putText(
                frame,
                f"Detection: {processing_time:.1f} ms",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Inference FPS: {fps:.1f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # 7. Display webcam
            cv2.imshow(
                "GestureDrone - Hand Tracking",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    # 8. Release resources
    camera.release()
    cv2.destroyAllWindows()

    print("Hand tracking stopped.")


if __name__ == "__main__":
    main()
