import cv2
import mediapipe as mp
from collections import deque
import math

# ---------------- Mediapipe Setup ----------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# --- CORRECTED: Custom Multi-Color Drawing Styles ---
# Define colors for each part of the hand in BGR format
PALM_COLOR = (0, 128, 0)       # Dark Green
THUMB_COLOR = (200, 100, 0)     # Dark Blue/Purple
INDEX_FINGER_COLOR = (0, 255, 0) # Green
MIDDLE_FINGER_COLOR = (0, 0, 255) # Red
RING_FINGER_COLOR = (0, 255, 255) # Cyan
PINKY_FINGER_COLOR = (255, 0, 255) # Magenta
LANDMARK_COLOR = (255, 255, 255) # White for all landmarks

# Define the connections for each part of the hand directly
# This is more robust than relying on list indices
HAND_PART_CONNECTIONS = {
    'palm': frozenset([(0, 5), (5, 9), (9, 13), (13, 17), (17, 0)]),
    'thumb': frozenset([(1, 2), (2, 3), (3, 4)]),
    'index': frozenset([(5, 6), (6, 7), (7, 8)]),
    'middle': frozenset([(9, 10), (10, 11), (11, 12)]),
    'ring': frozenset([(13, 14), (14, 15), (15, 16)]),
    'pinky': frozenset([(17, 18), (18, 19), (19, 20)]),
}

# Create a dictionary of DrawingSpec objects for each part's connections
CONNECTION_STYLES = {
    'palm': mp_drawing.DrawingSpec(color=PALM_COLOR, thickness=2),
    'thumb': mp_drawing.DrawingSpec(color=THUMB_COLOR, thickness=3),
    'index': mp_drawing.DrawingSpec(color=INDEX_FINGER_COLOR, thickness=3),
    'middle': mp_drawing.DrawingSpec(color=MIDDLE_FINGER_COLOR, thickness=3),
    'ring': mp_drawing.DrawingSpec(color=RING_FINGER_COLOR, thickness=3),
    'pinky': mp_drawing.DrawingSpec(color=PINKY_FINGER_COLOR, thickness=3),
}

# A single style for all landmarks
LANDMARK_STYLE = mp_drawing.DrawingSpec(color=LANDMARK_COLOR, thickness=5, circle_radius=4)
# ---------------------------------------------------

# ---------------- PARAMETERS ----------------
SMOOTHING_WINDOW = 7
MIN_OBSERVATIONS = 3
DETECTION_CONFIDENCE = 0.9
TRACKING_CONFIDENCE = 0.9
ANGLE_THRESHOLD = 150.0

# ---------------- Helper Functions ----------------
# (All helper functions remain the same)
def angle_between(a, b, c):
    bax = a.x - b.x
    bay = a.y - b.y
    bcx = c.x - b.x
    bcy = c.y - b.y
    mag1 = math.hypot(bax, bay)
    mag2 = math.hypot(bcx, bcy)
    if mag1 == 0 or mag2 == 0:
        return None
    dot = bax*bcx + bay*bcy
    cosv = max(-1.0, min(1.0, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cosv))

def is_landmark_valid(landmark):
    return (landmark is not None and -0.1 < landmark.x < 1.1 and -0.1 < landmark.y < 1.1)

# -------- Robust Rotation-Based Method --------
def fingers_up_robust(hand_landmarks):
    res = []
    try:
        a, b, c = hand_landmarks.landmark[2], hand_landmarks.landmark[3], hand_landmarks.landmark[4]
    except Exception:
        a = b = c = None

    if not (a and b and c) or not (is_landmark_valid(a) and is_landmark_valid(b) and is_landmark_valid(c)):
        res.append(-1)
    else:
        ang = angle_between(a, b, c)
        res.append(1 if ang and ang > ANGLE_THRESHOLD else 0)

    finger_triples = [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]
    for mcp_idx, pip_idx, tip_idx in finger_triples:
        mcp = hand_landmarks.landmark[mcp_idx]
        pip = hand_landmarks.landmark[pip_idx]
        tip = hand_landmarks.landmark[tip_idx]
        if not (is_landmark_valid(mcp) and is_landmark_valid(pip) and is_landmark_valid(tip)):
            res.append(-1)
            continue
        ang = angle_between(mcp, pip, tip)
        res.append(1 if ang and ang > ANGLE_THRESHOLD else 0)

    return res

def majority_finger_state(history):
    if not history:
        return None
    result = []
    for i in range(5):
        vals = [h[i] for h in history if h is not None and h[i] != -1]
        if len(vals) < MIN_OBSERVATIONS:
            result.append(None)
        else:
            ones = sum(vals)
            result.append(1 if ones > (len(vals)/2.0) else 0)
    return result

# -------- Simple Thumb/Z-Axis Method --------
def fingers_up_simple(hand_landmarks, hand_label):
    fingers = []
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    wrist = hand_landmarks.landmark[0]

    if hand_label == "Right":
        fingers.append(1 if thumb_tip.x > thumb_ip.x and abs(thumb_tip.z - wrist.z) < 0.1 else 0)
    else:
        fingers.append(1 if thumb_tip.x < thumb_ip.x and abs(thumb_tip.z - wrist.z) < 0.1 else 0)

    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]
    for tip, pip in zip(finger_tips, finger_pips):
        fingers.append(1 if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y else 0)

    return fingers

# -------- Merge Method: average of both --------
def merged_finger_count(hand_landmarks, hand_label, history):
    robust_state = fingers_up_robust(hand_landmarks)
    history[hand_label].append(robust_state)
    robust_major = majority_finger_state(list(history[hand_label]))
    robust_count = sum([v for v in robust_major if v is not None]) if robust_major else 0

    simple_state = fingers_up_simple(hand_landmarks, hand_label)
    simple_count = sum(simple_state)

    merged_count = max(robust_count, simple_count)

    return merged_count, robust_count, simple_count

# ---------------- MAIN LOOP ----------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

history = {"Left": deque(maxlen=SMOOTHING_WINDOW), "Right": deque(maxlen=SMOOTHING_WINDOW)}

with mp_hands.Hands(max_num_hands=2,
                    min_detection_confidence=DETECTION_CONFIDENCE,
                    min_tracking_confidence=TRACKING_CONFIDENCE) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        dh, dw, _ = frame.shape

        if results.multi_hand_landmarks and results.multi_handedness:
            seen = set()
            for idx, (hand_landmarks, handedness) in enumerate(zip(results.multi_hand_landmarks, results.multi_handedness)):
                raw_label = handedness.classification[0].label
                hand_label = "Right" if raw_label == "Left" else "Left"
                seen.add(hand_label)

                merged_count, robust_count, simple_count = merged_finger_count(hand_landmarks, hand_label, history)

                # <<< --- CORRECTED DRAWING LOGIC --- >>>
                # Draw connections for each part with its specific style
                for part, connections in HAND_PART_CONNECTIONS.items():
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        connections,
                        connection_drawing_spec=CONNECTION_STYLES[part]
                    )
                
                # Draw all landmarks on top with a single style
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    connections=None, # Do not draw connections here
                    landmark_drawing_spec=LANDMARK_STYLE
                )
                # <<< --- END OF CORRECTED LOGIC --- >>>
                
                # Determine the base x-position for the text (left or right side)
                base_x = 10 if hand_label == "Left" else dw - 320 

                # Create the text lines
                line1 = f'{hand_label} Hand | Merged Count: {merged_count}'
                line2 = f'Angle Count (R): {robust_count}'
                line3 = f'Landmark Count (S): {simple_count}'

                # Put the text on the screen on separate lines
                cv2.putText(frame, line1, (base_x, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                cv2.putText(frame, line2, (base_x, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, line3, (base_x, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            for label in ("Left", "Right"):
                if label not in seen:
                    history[label].append(None)
        else:
            history["Left"].append(None)
            history["Right"].append(None)
            cv2.putText(frame, "No Hand Detected", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.imshow("Merged Finger Counter", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()