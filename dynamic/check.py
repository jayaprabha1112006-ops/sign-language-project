import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import load_model

# ---------------------------
# Load data and model
# ---------------------------
X = np.load(r"C:\Users\jayap\OneDrive\Desktop\mini project\dynamic\X.npy")
y_true = np.load(r"C:\Users\jayap\OneDrive\Desktop\mini project\dynamic\y.npy")

model = load_model("gesture_model_final.h5")

# ---------------------------
# Predict classes
# ---------------------------
y_pred_probs = model.predict(X, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

# ---------------------------
# Confusion Matrix
# ---------------------------
cm = confusion_matrix(y_true, y_pred)

# ---------------------------
# Class labels (use your gestures list)
# ---------------------------
class_labels = [
    "Help", "Hi", "i Love You", "is", "me", "my",
    "name", "no", "please", "thank you", "yes"
]

# ---------------------------
# Plot Confusion Matrix
# ---------------------------
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_labels,
    yticklabels=class_labels
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix for Dynamic Gesture Recognition (LSTM)")
plt.tight_layout()
plt.show()
