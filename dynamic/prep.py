# prep.py
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import joblib

# -------------------------------
# Load dataset
# -------------------------------
X = np.load(r"C:\Users\jayap\OneDrive\Desktop\mini project\dynamic\X.npy")
y = np.load(r"C:\Users\jayap\OneDrive\Desktop\mini project\dynamic\y.npy")

num_classes = len(np.unique(y))
y_encoded = to_categorical(y, num_classes=num_classes)

# -------------------------------
# Normalize landmarks
# -------------------------------
nsamples, seq_len, nfeatures = X.shape
X_flat = X.reshape(-1, nfeatures)  # flatten to 2D for scaler

scaler = MinMaxScaler(feature_range=(-1, 1))
X_scaled_flat = scaler.fit_transform(X_flat)

# Save scaler for live prediction
joblib.dump(scaler, "scaler.save")

# Reshape back to sequences
X_scaled = X_scaled_flat.reshape(nsamples, seq_len, nfeatures)

# -------------------------------
# Train/Validation Split
# -------------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, shuffle=True
)

# -------------------------------
# Build LSTM model
# -------------------------------
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(seq_len, nfeatures)),
    Dropout(0.3),
    LSTM(128),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# -------------------------------
# Callbacks
# -------------------------------
checkpoint = ModelCheckpoint(
    "gesture_model_final.h5", monitor="val_accuracy",
    save_best_only=True, verbose=1
)
early_stop = EarlyStopping(monitor="val_loss", patience=10, verbose=1, restore_best_weights=True)

# -------------------------------
# Train model
# -------------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=8,
    callbacks=[checkpoint, early_stop],
    shuffle=True
)

print("Training complete. Model saved as gesture_model_final.h5")
import matplotlib.pyplot as plt

# Accuracy plot
plt.figure()
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training vs Validation Accuracy')
plt.show()

# Loss plot
plt.figure()
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.title('Training vs Validation Loss')
plt.show()
