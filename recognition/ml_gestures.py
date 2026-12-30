
import math
import joblib

from pathlib import Path


class MLGestureRecognizer:

    def __init__(self, confidence_threshold=0.65):

        # Find the trained Random Forest model
        model_path = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "gesture_classifier.pkl"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Gesture model not found: {model_path}"
            )

        # Load trained model
        model_data = joblib.load(model_path)

        self.model = model_data["model"]
        self.confidence_threshold = confidence_threshold

        print("ML Gesture Recognizer loaded successfully!")

    def extract_features(self, hand, width, height):

        coordinates = []

        # Extract all 21 MediaPipe landmarks
        for landmark in hand:

            x = landmark.x * width
            y = landmark.y * height
            z = landmark.z * width

            coordinates.append((x, y, z))

        # Use wrist as origin
        wrist = coordinates[0]

        # Normalize using middle finger MCP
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

    def predict(self, hand, width, height):

        # Extract normalized features
        features = self.extract_features(
            hand,
            width,
            height
        )

        if features is None:
            return "UNKNOWN", 0.0

        # Predict gesture probabilities
        probabilities = self.model.predict_proba(
            [features]
        )[0]

        # Find highest probability
        best_index = probabilities.argmax()

        gesture = str(self.model.classes_[best_index])
        confidence = float(probabilities[best_index])

        # Reject uncertain predictions
        if confidence < self.confidence_threshold:
            return "UNKNOWN", confidence

        return gesture, confidence
