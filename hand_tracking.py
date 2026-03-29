import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=2,min_detection_confidence=0.7,min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret,frame = cap.read()
    if not ret:
        print("Failed to Grab Frame")
        break

    frame =cv2.flip(frame,1) #selfie view 

    rgb_frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB) #convert rgb

    result = hands.process(rgb_frame) #processing

    if result.multi_hand_landmarks: #landmarks and cordinates
        for hand_no,hand_landmarks in enumerate(result.multi_hand_landmarks):
            mp_drawing.draw_landmarks(frame,hand_landmarks,mp_hands.HAND_CONNECTIONS)

            print(f"\nHand {hand_no+1} landmarks:")
            for idx,landmark in enumerate(hand_landmarks.landmark):
                h,w,_ =frame.shape
                x,y = int(landmark.x *w), int(landmark.y *h)
                #print(f"  Landmark{idx}: (x={x}, y= {y})")
    
    cv2.imshow("Hand Tracking",frame)

    if cv2.waitKey(1) & 0xFF ==ord('q'):
        break
cap.release()
cv2.destroyAllWindows()