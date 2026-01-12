import cv2
import os

WORD = "i love you"   # change this for each word
SAVE_DIR = f"dynamic_dataset/{WORD}"
os.makedirs(SAVE_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

print("Press 'r' to record, 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Recording", frame)
    key = cv2.waitKey(1) & 0xFF

    # Start recording
    if key == ord('r'):
        count += 1
        video_path = f"{SAVE_DIR}/{WORD}_{count}.avi"
        out = cv2.VideoWriter(
            video_path,
            cv2.VideoWriter_fourcc(*'XVID'),
            20,
            (frame.shape[1], frame.shape[0])
        )

        frames = 0
        while frames < 40:  # ~2 seconds
            ret, frame = cap.read()
            out.write(frame)
            cv2.imshow("Recording", frame)
            cv2.waitKey(1)
            frames += 1

        out.release()
        print(f"Saved {video_path}")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
