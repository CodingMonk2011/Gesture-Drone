
import cv2
import mediapipe as mp
import time

from pathlib import Path

from recognition.landmarks import extract_landmarks
from recognition.movement_detection import MovementDetector
from recognition.ml_gestures import MLGestureRecognizer

from control.command_processor import CommandProcessor
from control.safety_checks import SafetyChecks


class HandTracker:

    def __init__(self):

        print("Initializing GestureDrone HandTracker...")

        # Initialize ML recognition
        self.ml_gesture_recognizer = MLGestureRecognizer(
            confidence_threshold=0.65
        )

        # Initialize webcam
        self.camera = cv2.VideoCapture(0)

        if not self.camera.isOpened():
            self.camera.release()
            raise RuntimeError("Could not access webcam.")

        # Initialize movement detection
        self.movement_detector = MovementDetector(
            threshold=0.01,
            history_size=6
        )

        # Initialize command systems
        self.command_processor = CommandProcessor()
        self.safety_checks = SafetyChecks()

        # Locate MediaPipe model
        model_path = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "hand_landmarker.task"
        )

        if not model_path.exists():
            self.camera.release()
            raise FileNotFoundError(
                f"Hand tracking model not found: {model_path}"
            )

        # Initialize MediaPipe
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.landmarker = (
            mp.tasks.vision.HandLandmarker.create_from_options(options)
        )

        self.last_timestamp_ms = 0
        self.closed = False

        print("HandTracker initialized successfully!")

    def update(self):

        # Read webcam frame
        success, frame = self.camera.read()

        if not success:
            return {
                "state": "INACTIVE",
                "command": "NO_COMMAND"
            }

        # Mirror webcam image
        frame = cv2.flip(frame, 1)

        # Convert image to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Generate increasing timestamps
        timestamp_ms = int(time.monotonic() * 1000)

        timestamp_ms = max(
            timestamp_ms,
            self.last_timestamp_ms + 1
        )

        self.last_timestamp_ms = timestamp_ms

        # Detect hand
        results = self.landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        height, width = frame.shape[:2]

        # Default values
        gesture = "NO_HAND"
        movement = "STATIONARY"
        confidence = 0.0

        if results.hand_landmarks:

            hand = results.hand_landmarks[0]

            # Extract landmarks
            landmarks = extract_landmarks(hand)

            # Machine-learning gesture recognition
            gesture, confidence = (
                self.ml_gesture_recognizer.predict(
                    hand,
                    width,
                    height
                )
            )

            # Detect hand movement
            movement = self.movement_detector.detect_movement(
                landmarks
            )

            # Process gesture and movement
            command = self.command_processor.process(
                gesture,
                movement,
                landmarks
            )

            # Validate command
            command = self.safety_checks.validate(command)

        else:

            # Reset gesture tracking
            self.command_processor.reset()

            # Reset movement tracking
            self.movement_detector = MovementDetector(
                threshold=0.01,
                history_size=6
            )

            command = {
                "state": "INACTIVE",
                "command": "NO_COMMAND"
            }

        # --------------------------------
        # DISPLAY INFORMATION
        # --------------------------------

        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Movement: {movement}",
            (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Command: {command['command']}",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"ML Confidence: {confidence * 100:.1f}%",
            (10, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Display webcam
        cv2.imshow(
            "GestureDrone - Camera",
            frame
        )

        cv2.waitKey(1)

        return command

    def close(self):

        if self.closed:
            return

        self.camera.release()
        self.landmarker.close()
        cv2.destroyAllWindows()

        self.closed = True

        print("HandTracker stopped.")
