
import cv2


def main():
    # Open the default webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Could not access webcam.")
        return

    print("Webcam started. Press Q to quit.")

    while True:
        # Read a frame from the webcam
        success, frame = camera.read()

        if not success:
            print("Error: Could not read camera frame.")
            break

        # Mirror the image
        frame = cv2.flip(frame, 1)

        # Display the webcam feed
        cv2.imshow("GestureDrone - Webcam", frame)

        # Exit when Q is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
