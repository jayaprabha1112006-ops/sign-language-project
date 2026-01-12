
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import mediapipe as mp
import joblib


model = load_model("gesture_model_final.h5")
scaler = joblib.load("scaler.save")
gestures = ["Help", "Hi","i love you","is","me","my","name","no","please", "thank you","yes"]  # match label map


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

sequence = []
window_size = 30  
feature_size = 126  

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    
    left_hand = [0.0]*63
    right_hand = [0.0]*63
    hand_detected = False

    if results.multi_hand_landmarks and results.multi_handedness:
        hand_detected = True
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            raw_label = handedness.classification[0].label
            hand_label = "Right" if raw_label == "Left" else "Left"  # mirror fix

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            if hand_label == "Left":
                left_hand = landmarks
            else:
                right_hand = landmarks

            #skeleton
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            wrist = hand_landmarks.landmark[0]
            h, w, _ = frame.shape
            cx, cy = int(wrist.x*w), int(wrist.y*h)
            cv2.putText(frame, hand_label, (cx-30, cy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)  # RED

    # Combine hands
    lm_list = left_hand + right_hand

    
    if hand_detected:
        # Scale landmarks
        lm_list_scaled = scaler.transform([lm_list])[0]
        sequence.append(lm_list_scaled)

    # sliding window
    if len(sequence) > window_size:
        sequence.pop(0)

    # Predict gesture
    if hand_detected and len(sequence) == window_size:
        pred = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
        gesture = gestures[np.argmax(pred)]
        confidence = np.max(pred)
        if confidence > 0.5:  # threshold to reduce false positives
            cv2.putText(frame, f"Gesture: {gesture}", (10,50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)  # BLUE text

    cv2.imshow("Live Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
