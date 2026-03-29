import cv2
import mediapipe as mp
import numpy as np
import joblib

print("--- Real-Time Gesture Recognition ---")

# =============================================
# STEP 1: LOAD THE TRAINED MODEL AND ENCODER
# =============================================
try:
    model = joblib.load('xgboost_model.joblib')
    label_encoder = joblib.load('label_encoder.joblib')
except FileNotFoundError:
    print("\n[ERROR] Model or encoder files not found. Please run 'train_model.py'.")
    exit()

# =============================================
# STEP 2: REUSE HELPER FUNCTIONS (No changes here)
# =============================================
def normalize_landmarks(landmarks):
    wrist = landmarks[0]
    normalized = [(x - wrist[0], y - wrist[1], z - wrist[2]) for (x, y, z) in landmarks]
    max_val = max(abs(coord) for point in normalized for coord in point) + 1e-6
    normalized = [(x / max_val, y / max_val, z / max_val) for (x, y, z) in normalized]
    return np.array(normalized).flatten()

def angle_3points(a, b, c):
    vec_ba = np.array(a) - np.array(b)
    vec_bc = np.array(c) - np.array(b)
    dot_product = np.dot(vec_ba, vec_bc)
    norm_ba = np.linalg.norm(vec_ba)
    norm_bc = np.linalg.norm(vec_bc)
    if norm_ba == 0 or norm_bc == 0: return 0.0
    cos_angle = np.clip(dot_product / (norm_ba * norm_bc), -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))

def extract_angles(landmarks):
    angles = []
    angles.append(angle_3points(landmarks[2], landmarks[3], landmarks[4]))
    angles.append(angle_3points(landmarks[5], landmarks[6], landmarks[8]))
    angles.append(angle_3points(landmarks[9], landmarks[10], landmarks[12]))
    angles.append(angle_3points(landmarks[13], landmarks[14], landmarks[16]))
    angles.append(angle_3points(landmarks[17], landmarks[18], landmarks[20]))
    return np.array(angles)

# =============================================
# STEP 3: SETUP MEDIAPIPE AND OPENCV
# =============================================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0)

# <<< MODIFICATION: Define a larger window size >>>
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720
WINDOW_NAME = "Real-Time Gesture Recognition"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)


with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        display_text = "NIL"
        
        if results.multi_hand_landmarks:
            detected_gestures = []
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                mp_drawing.draw_landmarks(
                    image, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )

                landmarks = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
                normalized_coords = normalize_landmarks(landmarks)
                angles = extract_angles(landmarks)
                handedness_label = results.multi_handedness[idx].classification[0].label
                handedness_encoded = 1 if handedness_label == 'Right' else 0
                feature_vector = np.concatenate([normalized_coords, angles, [handedness_encoded]]).reshape(1, -1)

                prediction_index = model.predict(feature_vector)[0]
                predicted_label = label_encoder.inverse_transform([prediction_index])[0]
                
                detected_gestures.append(f"{handedness_label}: {predicted_label}")
            
            display_text = " | ".join(detected_gestures)

        # Create a black box for the text
        cv2.rectangle(image, (0, 0), (image.shape[1], 60), (0, 0, 0), -1)
        # Put the gesture text on the screen
        cv2.putText(image, display_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3, cv2.LINE_AA)

        # <<< MODIFICATION: Resize the image before displaying it >>>
        # This will stretch the image to our desired display size
        display_image = cv2.resize(image, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
        cv2.imshow(WINDOW_NAME, display_image)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()