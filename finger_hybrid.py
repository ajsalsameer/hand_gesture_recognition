import cv2
import mediapipe as mp
from collections import deque
import math

# ---------------- Mediapipe Setup ----------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# ---------------- PARAMETERS ----------------
SMOOTHING_WINDOW = 7
MIN_OBSERVATIONS = 3
DETECTION_CONFIDENCE = 0.9
TRACKING_CONFIDENCE = 0.9
ANGLE_THRESHOLD = 150.0

# ---------------- Helper Functions ----------------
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
def fingers_up_robust(hand_landmarks, handedness_label):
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

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        display = cv2.flip(frame, 1)
        dh, dw, _ = display.shape

        if results.multi_hand_landmarks and results.multi_handedness:
            seen = set()
            for idx, (hand_landmarks, handedness) in enumerate(zip(results.multi_hand_landmarks, results.multi_handedness)):
                label = handedness.classification[0].label
                seen.add(label)
                # Robust method
                robust_state = fingers_up_robust(hand_landmarks, label)
                history[label].append(robust_state)
                robust_major = majority_finger_state(list(history[label]))
                robust_count = sum([v for v in robust_major if v is not None]) if robust_major else 0
                # Simple method
                simple_state = fingers_up_simple(hand_landmarks, label)
                simple_count = sum(simple_state)

                mp_drawing.draw_landmarks(display, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                text = f'{label} Hand | Robust: {robust_count} | Simple: {simple_count}'
                cv2.putText(display, text, (10, 40 + idx*40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            for label in ("Left", "Right"):
                if label not in seen:
                    history[label].append(None)
        else:
            history["Left"].append(None)
            history["Right"].append(None)
            cv2.putText(display, "No Hand Detected", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.imshow("Combined Finger Counter", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
