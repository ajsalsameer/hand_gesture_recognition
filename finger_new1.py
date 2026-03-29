import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def fingers_up(hand_landmarks, hand_label):
    fingers = []

    # Thumb (extra check using Z to avoid false positives when thumb goes back)
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    wrist = hand_landmarks.landmark[0]

    if hand_label == "Right":
        if thumb_tip.x > thumb_ip.x and abs(thumb_tip.z - wrist.z) < 0.1:
            fingers.append(1)
        else:
            fingers.append(0)
    else:  # Left hand
        if thumb_tip.x < thumb_ip.x and abs(thumb_tip.z - wrist.z) < 0.1:
            fingers.append(1)
        else:
            fingers.append(0)

    # Index, Middle, Ring, Pinky
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    for tip, pip in zip(finger_tips, finger_pips):
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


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

        # Mirror view
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks and results.multi_handedness:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Correct Left/Right label for mirror view
                raw_label = results.multi_handedness[idx].classification[0].label
                hand_label = "Left" if raw_label == "Left" else "Right"

                # Count fingers
                finger_state = fingers_up(hand_landmarks, hand_label)
                finger_count = sum(finger_state)

                display_text = f'{hand_label} Hand: {finger_count}'
                cv2.putText(frame, display_text, (10, 60 + idx * 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        else:
            cv2.putText(frame, "No Hand", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Finger Counter", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
