# finger_count_rotation_robust.py
import cv2
import mediapipe as mp
from collections import deque
import math

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# PARAMETERS (tune if needed)
SMOOTHING_WINDOW = 7        # number of latest frames to consider
MIN_OBSERVATIONS = 3        # minimum valid frames required per finger to decide
DETECTION_CONFIDENCE = 0.9
TRACKING_CONFIDENCE = 0.9
ANGLE_THRESHOLD = 150.0     # angle (degrees) above which a finger is considered "straight"/extended

# helpers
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
        if ang is None:
            res.append(-1)
        else:
            res.append(1 if ang > ANGLE_THRESHOLD else 0)

    finger_triples = [
        (5, 6, 8),
        (9, 10, 12),
        (13, 14, 16),
        (17, 18, 20)
    ]

    for (mcp_idx, pip_idx, tip_idx) in finger_triples:
        mcp = hand_landmarks.landmark[mcp_idx]
        pip = hand_landmarks.landmark[pip_idx]
        tip = hand_landmarks.landmark[tip_idx]

        if not (is_landmark_valid(mcp) and is_landmark_valid(pip) and is_landmark_valid(tip)):
            res.append(-1)
            continue

        ang = angle_between(mcp, pip, tip)
        if ang is None:
            res.append(-1)
        else:
            res.append(1 if ang > ANGLE_THRESHOLD else 0)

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
            result.append(1 if ones > (len(vals) / 2.0) else 0)
    return result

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
            print("Failed to read frame")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks and results.multi_handedness:
            seen = set()
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = handedness.classification[0].label
                seen.add(label)
                state = fingers_up_robust(hand_landmarks, label)
                history[label].append(state)
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            for label in ("Left", "Right"):
                if label not in seen:
                    history[label].append(None)
        else:
            history["Left"].append(None)
            history["Right"].append(None)

        left_major = majority_finger_state(list(history["Left"]))
        right_major = majority_finger_state(list(history["Right"]))

        display = cv2.flip(frame, 1)
        dh, dw, _ = display.shape

        if left_major is not None:
            left_known = [v for v in left_major if v is not None]
            left_count = sum(left_known) if left_known else 0
            display_text_left = f'Left: {left_count}'
            if len(left_known) < 5:
                display_text_left += f' ({len(left_known)}/5 visible)'
        else:
            display_text_left = 'Left: -'

        if right_major is not None:
            right_known = [v for v in right_major if v is not None]
            right_count = sum(right_known) if right_known else 0
            display_text_right = f'Right: {right_count}'
            if len(right_known) < 5:
                display_text_right += f' ({len(right_known)}/5 visible)'
        else:
            display_text_right = 'Right: -'

        cv2.putText(display, display_text_left, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(display, display_text_right, (dw - 260, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("Rotation-robust Two-Hand Counter", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
