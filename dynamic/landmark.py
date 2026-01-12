import cv2
import mediapipe as mp
import numpy as np
import os

# -----------------------------
# Config
# -----------------------------
DATASET_PATH = "dynamic_dataset"  # folder with subfolders per gesture
SEQUENCE_LENGTH = 30              # frames per sequence
NUM_HANDS = 2                     # left + right
LANDMARKS_PER_HAND = 21           # Mediapipe hand landmarks

# -----------------------------
# Mediapipe setup
# -----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=NUM_HANDS)

# -----------------------------
# Prepare dataset arrays
# -----------------------------
X = []
y = []

labels = sorted(os.listdir(DATASET_PATH))  # keep consistent order
label_map = {label: idx for idx, label in enumerate(labels)}

# -----------------------------
# Extract landmarks
# -----------------------------
for label in labels:
    folder = os.path.join(DATASET_PATH, label)
    for video_file in os.listdir(folder):
        video_path = os.path.join(folder, video_file)
        cap = cv2.VideoCapture(video_path)
        sequence = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            # Initialize both hands with zeros
            left_hand = [0.0] * (LANDMARKS_PER_HAND * 3)
            right_hand = [0.0] * (LANDMARKS_PER_HAND * 3)

            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks, results.multi_handedness
                ):
                    raw_label = handedness.classification[0].label
                    hand_label = "Right" if raw_label == "Left" else "Left"

                    landmarks = []
                    for lm in hand_landmarks.landmark:
                        landmarks.extend([float(lm.x), float(lm.y), float(lm.z)])

                    if hand_label == "Left":
                        left_hand = landmarks
                    else:
                        right_hand = landmarks

            # Combine hands to 126 features
            frame_landmarks = left_hand + right_hand
            sequence.append(frame_landmarks)

        cap.release()

        # Pad / truncate sequence to SEQUENCE_LENGTH
        if len(sequence) < SEQUENCE_LENGTH:
            while len(sequence) < SEQUENCE_LENGTH:
                sequence.append([0.0] * (NUM_HANDS * LANDMARKS_PER_HAND * 3))
        else:
            sequence = sequence[:SEQUENCE_LENGTH]

        # Add to dataset
        X.append(sequence)
        y.append(label_map[label])

# -----------------------------
# Convert to numpy arrays and save
# -----------------------------
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

np.save("X.npy", X)
np.save("y.npy", y)

print("Dataset saved!")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Label map:", label_map)
