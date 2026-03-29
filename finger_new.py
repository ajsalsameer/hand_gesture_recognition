import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
HAND_LANDMARKS = mp_hands.HandLandmark

def distance(p1, p2):
    """Calculates the Euclidean distance between two landmark points."""
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

def count_fingers_final(hand_landmarks):
    """
    Counts fingers using a hybrid method:
    - Thumb: Based on its normalized distance from the index finger.
    - Other 4 Fingers: Based on the vertical position of their tips vs joints.
    This is a highly reliable method.
    """
    if not hand_landmarks:
        return 0

    # This threshold can be tweaked if needed (0.5 to 0.7 is a good range)
    THUMB_DISTANCE_THRESHOLD = 0.5

    fingers_up_count = 0

    # --- Four Fingers (Index, Middle, Ring, Pinky) ---
    # A finger is up if its tip's y-coordinate is less than its PIP joint's y-coordinate.
    finger_tip_ids = [
        HAND_LANDMARKS.INDEX_FINGER_TIP, HAND_LANDMARKS.MIDDLE_FINGER_TIP,
        HAND_LANDMARKS.RING_FINGER_TIP, HAND_LANDMARKS.PINKY_TIP
    ]
    finger_pip_ids = [
        HAND_LANDMARKS.INDEX_FINGER_PIP, HAND_LANDMARKS.MIDDLE_FINGER_PIP,
        HAND_LANDMARKS.RING_FINGER_PIP, HAND_LANDMARKS.PINKY_PIP
    ]

    for i in range(4):
        tip_y = hand_landmarks.landmark[finger_tip_ids[i]].y
        pip_y = hand_landmarks.landmark[finger_pip_ids[i]].y
        if tip_y < pip_y:
            fingers_up_count += 1
            
    # --- Thumb ---
    # The thumb is up if the distance between its tip and the index finger's base
    # is greater than a threshold. We normalize this distance by the hand size.
    thumb_tip = hand_landmarks.landmark[HAND_LANDMARKS.THUMB_TIP]
    index_mcp = hand_landmarks.landmark[HAND_LANDMARKS.INDEX_FINGER_MCP]
    wrist = hand_landmarks.landmark[HAND_LANDMARKS.WRIST]

    # Calculate the distance between the thumb tip and the index finger base.
    dist_thumb_index = distance(thumb_tip, index_mcp)
    
    # Calculate a reference distance for normalization (e.g., hand 'height').
    hand_size_ref = distance(wrist, index_mcp)

    # If the normalized distance is greater than the threshold, the thumb is up.
    if hand_size_ref > 0 and (dist_thumb_index / hand_size_ref) > THUMB_DISTANCE_THRESHOLD:
        fingers_up_count += 1
            
    return fingers_up_count


# --- Main Application Loop ---

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Flip for a mirror view
        frame = cv2.flip(frame, 1)
        frame_height, frame_width, _ = frame.shape

        # Process the frame
        # THIS IS THE CORRECTED LINE:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Count fingers using the new final method
                finger_count = count_fingers_final(hand_landmarks)
                label = handedness.classification[0].label  # "Left" or "Right"

                # --- FIX FOR TEXT OVERLAP ---
                text = f'{label} Hand: {finger_count}'
                if label == "Left":
                    text_pos = (50, 50)
                else: # Right
                    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
                    text_pos = (frame_width - text_size[0] - 50, 50)
                
                cv2.putText(frame, text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Finger Counter", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()