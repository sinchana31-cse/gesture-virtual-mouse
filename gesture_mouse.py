import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# -------- CAMERA --------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(3, 640)
cap.set(4, 480)

# -------- SCREEN --------
screen_w, screen_h = pyautogui.size()

# -------- MEDIAPIPE --------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# -------- VARIABLES --------
prev_x, prev_y = 0, 0
smoothening = 7
frameR = 100

prev_scroll_y = 0

def fingers_up(lm):
    fingers = []

    # Thumb (ignore direction issue by relaxing)
    fingers.append(1 if abs(lm[4].x - lm[3].x) > 0.02 else 0)

    # Other fingers
    fingers.append(1 if lm[8].y < lm[6].y else 0)   # index
    fingers.append(1 if lm[12].y < lm[10].y else 0) # middle
    fingers.append(1 if lm[16].y < lm[14].y else 0) # ring
    fingers.append(1 if lm[20].y < lm[18].y else 0) # pinky

    return fingers

while True:
    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:

            lm = hand_landmarks.landmark
            finger_state = fingers_up(lm)

            # Index finger
            x1 = int(lm[8].x * w)
            y1 = int(lm[8].y * h)

            # ---------------- MOVE ----------------
            if finger_state[1] == 1 and finger_state[2] == 0:

                screen_x = np.interp(x1, (frameR, w-frameR), (0, screen_w))
                screen_y = np.interp(y1, (frameR, h-frameR), (0, screen_h))

                curr_x = prev_x + (screen_x - prev_x) / smoothening
                curr_y = prev_y + (screen_y - prev_y) / smoothening

                pyautogui.moveTo(curr_x, curr_y)
                prev_x, prev_y = curr_x, curr_y

            # ---------------- CLICK ----------------
            if finger_state[1] == 1 and finger_state[2] == 1:

                x2 = int(lm[12].x * w)
                y2 = int(lm[12].y * h)

                distance = np.hypot(x2 - x1, y2 - y1)

                if distance < 30:
                    pyautogui.click()
                    pyautogui.sleep(0.3)

            # ---------------- SCROLL ----------------
            # ---------------- SCROLL ----------------
# 3 fingers (index + middle + ring)
        if finger_state[1] == 1 and finger_state[2] == 1 and finger_state[3] == 1:

            if prev_scroll_y != 0:
                diff = y1 - prev_scroll_y

                if abs(diff) > 5:
                    pyautogui.scroll(-diff)

            prev_scroll_y = y1
        else:
            prev_scroll_y = 0
            # Draw
            cv2.circle(img, (x1, y1), 10, (0, 255, 0), cv2.FILLED)
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Gesture Mouse", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()