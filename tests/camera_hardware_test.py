import cv2
import time

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Could not open webcam.")
    raise SystemExit(1)

width = camera.get(cv2.CAP_PROP_FRAME_WIDTH)
height = camera.get(cv2.CAP_PROP_FRAME_HEIGHT)

print(f"Resolution: {int(width)} x {int(height)}")

frames = 0
start = time.time()

print("Camera running. Press Q to stop.")

while True:
    success, frame = camera.read()

    if not success:
        print("ERROR: Frame capture failed.")
        break

    frames += 1

    cv2.imshow("GestureDrone Camera Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

elapsed = time.time() - start

print(f"Frames captured: {frames}")
print(f"Test duration: {elapsed:.2f} seconds")
print(f"Average FPS: {frames / elapsed:.2f}")

camera.release()
cv2.destroyAllWindows()