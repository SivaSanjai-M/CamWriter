import cv2
import mediapipe as mp
import numpy as np
import math
import time

# ---------------- CONFIG ----------------
DRAW_COLORS = [(0,0,255),(0,255,0),(255,0,0),(0,255,255),(255,0,255)]
BRUSH_SIZE = 7
ERASER_RADIUS = 30
PINCH_DRAW = 0.065
PINCH_ERASE = 0.08
OPEN_CLEAR_FRAMES = 12
COLOR_COOLDOWN = 12

# ---------------- MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.6)

# ---------------- HELPERS ----------------
def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def fingers_up(lm):
    tips = [4,8,12,16,20]
    pips = [3,6,10,14,18]
    up = []
    for i,t in enumerate(tips):
        if i == 0:
            up.append(abs(lm[t].x - lm[pips[i]].x) > 0.05)
        else:
            up.append(lm[t].y < lm[pips[i]].y)
    return up

# ---------------- STATE ----------------
strokes = []
current = None
prev = None
color_i = 0
clear_frames = 0
color_cd = 0

cap = cv2.VideoCapture(0)
canvas = None

# ---------------- MAIN LOOP ----------------
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        if canvas is None:
            canvas = np.zeros_like(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        mode = "IDLE"

        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            lm = hand.landmark

            idx = (lm[8].x, lm[8].y)
            thb = (lm[4].x, lm[4].y)
            mid = (lm[12].x, lm[12].y)
            idx_px = (int(idx[0]*w), int(idx[1]*h))

            d_draw = dist(idx, thb)
            d_erase = dist(idx, mid)
            f = fingers_up(lm)

            # ---------- CLEAR ----------
            if sum(f) == 5:
                clear_frames += 1
            else:
                clear_frames = 0

            if clear_frames > OPEN_CLEAR_FRAMES:
                strokes.clear()
                canvas[:] = 0
                current = None
                prev = None
                clear_frames = 0

            # ---------- COLOR ----------
            elif f[0] and sum(f[1:]) == 0:
                mode = "COLOR"
                if color_cd == 0:
                    color_i = (color_i + 1) % len(DRAW_COLORS)
                    color_cd = COLOR_COOLDOWN

            # ---------- ERASE ----------
            elif d_erase < PINCH_ERASE:
                mode = "ERASE"
                px, py = idx_px
                strokes = [
                    s for s in strokes
                    if all((x-px)**2 + (y-py)**2 > ERASER_RADIUS**2 for x,y in s["pts"])
                ]
                current = None
                prev = None

            # ---------- DRAW ----------
            elif d_draw < PINCH_DRAW:
                mode = "DRAW"
                if current is None:
                    current = {"pts": [], "c": DRAW_COLORS[color_i]}
                    prev = idx_px

                steps = max(1, int(math.dist(prev, idx_px) / 2))
                for i in range(steps):
                    x = int(prev[0] + (idx_px[0]-prev[0])*i/steps)
                    y = int(prev[1] + (idx_px[1]-prev[1])*i/steps)
                    current["pts"].append((x,y))
                prev = idx_px

            else:
                if current and len(current["pts"]) > 1:
                    strokes.append(current)
                current = None
                prev = None

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        if color_cd > 0:
            color_cd -= 1

        # ---------- RENDER ----------
        canvas[:] = 0
        for s in strokes:
            for i in range(1, len(s["pts"])):
                cv2.line(canvas, s["pts"][i-1], s["pts"][i], s["c"], BRUSH_SIZE)

        if current:
            for i in range(1, len(current["pts"])):
                cv2.line(canvas, current["pts"][i-1], current["pts"][i],
                         current["c"], BRUSH_SIZE)

        mask = canvas.sum(axis=2) > 0
        frame[mask] = canvas[mask]

        # ---------- UI ----------
        cv2.putText(frame, f"Mode: {mode}", (10,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        for i,c in enumerate(DRAW_COLORS):
            x = 30 + i*40
            cv2.rectangle(frame, (x, h-40), (x+30, h-10), c, -1)
            if i == color_i:
                cv2.rectangle(frame, (x-2, h-42), (x+32, h-8), (255,255,255), 2)

        cv2.imshow("Finger Pen Pro", frame)

        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        if k == ord('s'):
            cv2.imwrite(f"draw_{int(time.time())}.png", frame)

finally:
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
