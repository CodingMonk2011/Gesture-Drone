import cv2
import time

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Webcam could not open.")
    exit()

print("Camera connected!")

print("Resolution:",
      int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
      "x",
      int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)))

frames = 0
start = time.time()

while True:
    success, frame = camera.read()

    if not success:
        print("Frame capture failed.")
        break

    frames += 1
    cv2.imshow("GestureDrone Hardware Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

elapsed = time.time() - start

print("Frames captured:", frames)
print("Average FPS:", round(frames / elapsed, 2))

camera.release()
cv2.destroyAllWindows()