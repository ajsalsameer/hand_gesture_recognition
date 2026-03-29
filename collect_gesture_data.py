import cv2
import mediapipe as mp
import numpy as np
import csv
import math
import os

# Mediapipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles # <<< IMPROVEMENT: For better styling

# ==============================
#    Helper functions
# ==============================

def normalize_landmarks(landmarks):
    """
    Normalizes hand landmarks to be wrist-centered and scale-invariant.
    Args:
        landmarks (list): A list of (x, y, z) tuples for each landmark.
    Returns:
        np.array: A flattened 1D array of 63 normalized landmark coordinates.
    """
    wrist = landmarks[0]
    normalized = [(x - wrist[0], y - wrist[1], z - wrist[2]) for (x, y, z) in landmarks]

    # Find the maximum absolute value to scale all coordinates
    max_val = max(abs(coord) for point in normalized for coord in point) + 1e-6
    normalized = [(x / max_val, y / max_val, z / max_val) for (x, y, z) in normalized]

    return np.array(normalized).flatten()

def angle_3points(a, b, c):
    """
    Calculate the angle between 3 points (a, b, c) with vertex at b.
    Uses numpy for more efficient and readable vector operations.
    """
    # <<< IMPROVEMENT: Using NumPy for cleaner vector math >>>
    vec_ba = np.array(a) - np.array(b)
    vec_bc = np.array(c) - np.array(b)

    dot_product = np.dot(vec_ba, vec_bc)
    norm_ba = np.linalg.norm(vec_ba)
    norm_bc = np.linalg.norm(vec_bc)
    
    # Avoid division by zero
    if norm_ba == 0 or norm_bc == 0:
        return 0.0

    cos_angle = dot_product / (norm_ba * norm_bc)
    
    # Clamp the value to [-1, 1] to avoid math domain errors
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    
    angle = np.degrees(np.arccos(cos_angle))
    return angle

def extract_angles(landmarks):
    """
    Extracts 5 key angles from the finger joints to represent finger curl.
    Args:
        landmarks (list): A list of (x, y, z) tuples for each landmark.
    Returns:
        np.array: A 1D array of 5 angles.
    """
    angles = []
    # Joint indices based on MediaPipe hand landmark model
    # 
    # Thumb (angle at PIP joint)
    angles.append(angle_3points(landmarks[2], landmarks[3], landmarks[4]))
    # Index Finger (angle at PIP joint)
    angles.append(angle_3points(landmarks[5], landmarks[6], landmarks[8]))
    # Middle Finger (angle at PIP joint)
    angles.append(angle_3points(landmarks[9], landmarks[10], landmarks[12]))
    # Ring Finger (angle at PIP joint)
    angles.append(angle_3points(landmarks[13], landmarks[14], landmarks[16]))
    # Pinky Finger (angle at PIP joint)
    angles.append(angle_3points(landmarks[17], landmarks[18], landmarks[20]))
    
    return np.array(angles)

# ==============================
#    Data collection
# ==============================

def collect_data(label="unknown", output_file="hand_gesture_dataset.csv"):
    """
    Captures hand gestures from a webcam, processes them, and saves features
    to a CSV file upon a key press.
    """
    cap = cv2.VideoCapture(0)
    
    # <<< IMPROVEMENT: Open the file once, before the loop >>>
    file_exists = os.path.isfile(output_file)
    with open(output_file, mode="a", newline="") as f:
        writer = csv.writer(f)
        
        # Write header only if the file is new
        if not file_exists:
            # <<< IMPROVEMENT: Added 'handedness' column >>>
            header = [f"L{i}" for i in range(63)] + [f"A{i}" for i in range(5)] + ["handedness", "label"]
            writer.writerow(header)

        with mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        ) as hands:
            print(f"[INFO] Starting data collection for gesture: '{label}'")
            print("[INFO] Press 's' to save a sample, 'q' to quit.")
            saved_count = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    print("[ERROR] Failed to capture frame.")
                    break
                    
                # Flip the frame horizontally for a later selfie-view display
                frame = cv2.flip(frame, 1)

                # Process the frame
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(image)
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                if results.multi_hand_landmarks:
                    # <<< IMPROVEMENT: Iterate with enumerate to get index for handedness >>>
                    for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        # Draw styled landmarks
                        mp_drawing.draw_landmarks(
                            image,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                            mp_drawing_styles.get_default_hand_landmarks_style(),
                            mp_drawing_styles.get_default_hand_connections_style()
                        )
                
                # UI text
                cv2.putText(image, f"Collecting: {label}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.putText(image, f"Saved count: {saved_count}", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(image, "Press 's' to save | 'q' to quit", (10, image.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

                cv2.imshow("Data Collection", image)

                key = cv2.waitKey(5) & 0xFF
                if key == ord("q"):
                    break
                
                # <<< IMPROVEMENT: Save data only on 's' key press >>>
                if key == ord("s"):
                    if results.multi_hand_landmarks:
                        # Process and save for each detected hand
                        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                            landmarks = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
                            normalized_coords = normalize_landmarks(landmarks)
                            angles = extract_angles(landmarks)
                            
                            # <<< IMPROVEMENT: Get handedness (Left/Right) >>>
                            handedness_label = results.multi_handedness[idx].classification[0].label
                            
                            feature_vector = np.concatenate([normalized_coords, angles])
                            
                            # Write to the CSV file
                            writer.writerow(feature_vector.tolist() + [handedness_label, label])
                            saved_count += 1
                        print(f"[INFO] Saved sample #{saved_count} for '{label}'")
                    else:
                        print("[WARNING] No hand detected. Cannot save sample.")

    print("\n[INFO] Data collection stopped.")
    cap.release()
    cv2.destroyAllWindows()

# ==============================
#    Run the script
# ==============================

if __name__ == "__main__":
    gesture_label = input("Enter the gesture label (e.g., 'fist', 'open', 'peace'): ").strip().lower()
    if not gesture_label:
        print("[ERROR] Gesture label cannot be empty!")
    else:
        collect_data(label=gesture_label)