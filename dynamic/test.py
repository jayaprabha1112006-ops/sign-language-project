import numpy as np

# Load the saved dataset
X_PATH = r"C:\Users\jayap\OneDrive\Desktop\mini project\dynamic\X.npy"
y_PATH= r"C:\Users\jayap\OneDrive\Desktop\mini project\dynamic\y.npy"

import cv2
import os

LABELS = ["Help", "Hi","i love you","is","me","my","name", "no","please","thank you","yes"]  # make sure order matches your label_map

# Load dataset
X = np.load(X_PATH)
y = np.load(y_PATH)

num_samples, seq_len, feat_len = X.shape

print(f"Dataset shape: {X.shape}")
print(f"Number of classes: {len(np.unique(y))}")

# Check sequence length & feature size
if seq_len != 30:
    print("Warning: sequence length is not 30 frames!")
if feat_len != 126:
    print("Warning: feature length is not 126 (2 hands x 63)")

# Count all-zero sequences
all_zero_seq = 0
for i in range(num_samples):
    if np.count_nonzero(X[i]) == 0:
        all_zero_seq += 1
print(f"All-zero sequences: {all_zero_seq} / {num_samples}")

# Class balance
unique, counts = np.unique(y, return_counts=True)
print("Class distribution:")
for u, c in zip(unique, counts):
    print(f"{LABELS[u]}: {c} sequences")

# Visualize some sequences (first sample from each class)
def visualize_sequence(seq, window_name="Sequence"):
    for frame in seq:
        frame_img = np.zeros((480, 640, 3), dtype=np.uint8)
        # Left hand
        for i in range(0, 63, 3):
            x, y_ = int(frame[i]*640), int(frame[i+1]*480)
            cv2.circle(frame_img, (x, y_), 5, (0,0,255), -1)
        # Right hand
        for i in range(63, 126, 3):
            x, y_ = int(frame[i]*640), int(frame[i+1]*480)
            cv2.circle(frame_img, (x, y_), 5, (255,0,0), -1)
        cv2.imshow(window_name, frame_img)
        if cv2.waitKey(100) & 0xFF == 27:
            break
    cv2.destroyAllWindows()

# Pick one sequence per class to visualize
for cls in range(len(LABELS)):
    indices = np.where(y == cls)[0]
    if len(indices) > 0:
        print(f"Visualizing class {LABELS[cls]} (index {indices[0]})")
        visualize_sequence(X[indices[0]], window_name=f"{LABELS[cls]}")
