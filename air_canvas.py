# air_canvas_pro.py
# Multi-hand Air Canvas with dynamic high-quality color wheel (expand on hover),
# bottom control bar, neon mode, brush/eraser sizes, and hand-based palette selection.
# Requires: opencv-python, mediapipe, numpy

import cv2
import numpy as np
import mediapipe as mp
import time

# ---------------- Settings ----------------
MAX_HANDS = 4
DEFAULT_COLORS = [(0, 0, 255), (255, 0, 0), (0, 255, 0), (0, 255, 255)]  # R, B, G, Y
INIT_BRUSH = 8
INIT_ERASER = 50
MIN_BRUSH, MAX_BRUSH = 2, 80
MIN_ERASER, MAX_ERASER = 10, 200
NEON_MODE = False

# ---------------- MediaPipe init ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=MAX_HANDS, min_detection_confidence=0.7, min_tracking_confidence=0.6)

# ---------------- Video & canvas ----------------
cap = cv2.VideoCapture(0)
canvas = None

brush_size = INIT_BRUSH
eraser_size = INIT_ERASER
mode = "Brush"  # "Brush" or "Eraser"

# ---------------- UI layout ----------------
# Top-left fixed palette
palette = {"Red": (0, 0, 255), "Green": (0, 255, 0), "Blue": (255, 0, 0), "Eraser": (0, 0, 0)}
palette_positions = [(50, 10, 150, 60), (170, 10, 270, 60), (290, 10, 390, 60), (410, 10, 510, 60)]
selected_palette_color = (0, 0, 255)

# Top-right color wheel base parameters (generate at max size once)
WHEEL_BASE_RADIUS = 120          # base large radius used to generate highest-quality wheel
WHEEL_MIN_SCALE = 0.4            # small default scale
WHEEL_EXPAND_SCALE = 3.0        # triple size when expanded
wheel_center_margin = 16         # padding from top-right corner

# generate high-quality wheel (HSV mapping)
def generate_color_wheel(radius):
    size = radius * 2
    wheel = np.zeros((size, size, 3), dtype=np.uint8)
    cx, cy = radius, radius
    for y in range(size):
        for x in range(size):
            dx, dy = x - cx, y - cy
            r = np.sqrt(dx*dx + dy*dy)
            if r > radius or r < radius*0.45:
                continue
            angle = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
            hue = int(angle / 2)  # OpenCV H: 0-179
            sat = 255
            val = 255
            hsv = np.uint8([[[hue, sat, val]]])
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
            wheel[y, x] = bgr
    # create transparent-like inner circle (white center)
    cv2.circle(wheel, (cx, cy), int(radius * 0.45), (255,255,255), -1)
    # add subtle outer ring
    cv2.circle(wheel, (cx, cy), radius, (200,200,200), 2)
    return wheel

wheel_base = generate_color_wheel(WHEEL_BASE_RADIUS)

# dynamic wheel state
wheel_scale_current = WHEEL_MIN_SCALE
wheel_scale_target = WHEEL_MIN_SCALE
wheel_expanded = False
wheel_selected_color = selected_palette_color

# ---------------- helpers ----------------
def place_image_alpha(bg, fg, x, y):
    """Place fg onto bg at x,y. Assumes fg has no alpha; will overwrite region."""
    h, w = fg.shape[:2]
    if y+h > bg.shape[0] or x+w > bg.shape[1] or x<0 or y<0:
        return bg
    bg[y:y+h, x:x+w] = fg
    return bg

def draw_bottom_bar(frame, brush_size, eraser_size, mode, neon_on):
    h, w = frame.shape[:2]
    bar_h = 60
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (40,40,40), -1)
    alpha = 0.45
    cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
    # Mode text
    cv2.putText(frame, f"Mode: {mode}", (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    # Size meter: draw meter background and filled portion
    meter_x, meter_y = 160, h-45
    meter_w, meter_h = 220, 30
    cv2.rectangle(frame, (meter_x, meter_y), (meter_x+meter_w, meter_y+meter_h), (80,80,80), -1)
    # selected size depends on mode
    curr = eraser_size if mode=="Eraser" else brush_size
    max_val = MAX_ERASER if mode=="Eraser" else MAX_BRUSH
    min_val = MIN_ERASER if mode=="Eraser" else MIN_BRUSH
    frac = (curr - min_val) / (max_val - min_val)
    fill_w = int(meter_w * np.clip(frac,0,1))
    cv2.rectangle(frame, (meter_x, meter_y), (meter_x+fill_w, meter_y+meter_h), (0,200,255), -1)
    cv2.rectangle(frame, (meter_x, meter_y), (meter_x+meter_w, meter_y+meter_h), (200,200,200), 1)
    cv2.putText(frame, f"Size: {curr}", (meter_x + meter_w + 10, meter_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
    # Neon indicator
    neon_color = (0,255,0) if neon_on else (60,60,60)
    cv2.circle(frame, (meter_x+meter_w+140, meter_y+15), 10, neon_color, -1)
    cv2.putText(frame, "Neon [N]", (meter_x+meter_w+160, meter_y+22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

# ---------------- main loop ----------------
xp = [0]*MAX_HANDS
yp = [0]*MAX_HANDS

# For performance: create a blurred canvas copy only when neon is on
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    H, W = frame.shape[:2]
    if canvas is None:
        canvas = np.zeros_like(frame)

    # draw top-left palette
    for i,(name,c) in enumerate(palette.items()):
        x1,y1,x2,y2 = palette_positions[i]
        cv2.rectangle(frame, (x1,y1), (x2,y2), c, -1)
        cv2.putText(frame, name, (x1+8, y2-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        # selection border
        if c == selected_palette_color:
            cv2.rectangle(frame, (x1,y1), (x2,y2), (255,255,255), 3)

    # compute wheel placement (top-right)
    # wheel_base is generated at WHEEL_BASE_RADIUS; scale it
    wheel_center_x = W - wheel_center_margin - int(WHEEL_BASE_RADIUS * wheel_scale_current)
    wheel_center_y = wheel_center_margin
    wheel_draw_size = int(WHEEL_BASE_RADIUS * 2 * wheel_scale_current)
    # resize wheel from base
    wheel_resized = cv2.resize(wheel_base, (wheel_draw_size, wheel_draw_size), interpolation=cv2.INTER_LINEAR)
    wx, wy = wheel_center_x, wheel_center_y
    # place wheel_resized into frame (guard bounds)
    if wy + wheel_draw_size <= H and wx + wheel_draw_size <= W and wx>=0 and wy>=0:
        place_image_alpha(frame, wheel_resized, wx, wy)

    # Process hands
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    interacting_hand_index = None  # which hand is allowed to interact with palette/wheel (first present)
    if result.multi_hand_landmarks:
        # choose the first hand (order returned by MediaPipe) as interacting hand
        interacting_hand_index = 0

    # handle each detected hand for drawing (support multiple)
    if result.multi_hand_landmarks:
        for hidx, hand_landmarks in enumerate(result.multi_hand_landmarks):
            # build landmark list
            lm = []
            for id, l in enumerate(hand_landmarks.landmark):
                cx, cy = int(l.x * W), int(l.y * H)
                lm.append((cx, cy))

            # finger up detection (index and middle)
            if len(lm) >= 21:
                idx_x, idx_y = lm[8]
                mid_x, mid_y = lm[12]
                index_up = lm[8][1] < lm[6][1]
                middle_up = lm[12][1] < lm[10][1]
                # If this is interacting hand, allow palette and wheel selection
                is_interacting = (hidx == interacting_hand_index)

                # Palette top-left selection (requires two fingers up)
                if is_interacting and index_up and middle_up:
                    # reset drawing prev
                    xp[hidx], yp[hidx] = 0, 0
                    # palette check
                    for i,pos in enumerate(palette_positions):
                        x1,y1,x2,y2 = pos
                        if x1 < idx_x < x2 and y1 < idx_y < y2:
                            selected_palette_color = list(palette.values())[i]
                            # set draw color accordingly; picking palette selects brush mode unless Eraser
                            if selected_palette_color == (0,0,0):
                                mode = "Eraser"
                            else:
                                mode = "Brush"
                else:
                    # wheel handling (interacting hand only)
                    if is_interacting:
                        # if pointer inside wheel area, expand and pick color
                        if wx < idx_x < wx + wheel_draw_size and wy < idx_y < wy + wheel_draw_size:
                            wheel_scale_target = WHEEL_EXPAND_SCALE
                            # compute angle relative to wheel center (center coords)
                            cx = wx + wheel_draw_size//2
                            cy = wy + wheel_draw_size//2
                            dx, dy = idx_x - cx, idx_y - cy
                            r = np.hypot(dx, dy)
                            if r >= (wheel_draw_size//2)*0.45 and r <= (wheel_draw_size//2):
                                # angle to hue
                                angle = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
                                hue = int(angle / 2)  # 0..179
                                hsv = np.uint8([[[hue, 255, 255]]])
                                bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
                                selected_palette_color = tuple(int(v) for v in bgr)
                                # selecting color sets mode to brush
                                mode = "Brush"
                        else:
                            wheel_scale_target = WHEEL_MIN_SCALE

                    # Drawing mode: index finger up AND middle finger down
                    if index_up and (not middle_up):
                        # determine color for this hand:
                        # if this is interacting hand, use selected_palette_color else use default color for hand index
                        if hidx == interacting_hand_index:
                            draw_col = selected_palette_color
                        else:
                            draw_col = DEFAULT_COLORS[hidx % len(DEFAULT_COLORS)]
                        thickness = eraser_size if mode=="Eraser" and draw_col==(0,0,0) else (eraser_size if mode=="Eraser" else brush_size)
                        if xp[hidx] == 0 and yp[hidx] == 0:
                            xp[hidx], yp[hidx] = idx_x, idx_y
                        # Neon effect: draw additional softer strokes
                        if NEON_MODE:
                            # draw thicker translucent trails on canvas for glow effect
                            overlay = canvas.copy()
                            cv2.line(overlay, (xp[hidx], yp[hidx]), (idx_x, idx_y), draw_col, int(thickness*1.6))
                            blur = cv2.GaussianBlur(overlay, (0,0), sigmaX=15, sigmaY=15)
                            # combine by weighted add
                            canvas = cv2.addWeighted(canvas, 1.0, blur, 0.4, 0)
                            # main stroke
                            cv2.line(canvas, (xp[hidx], yp[hidx]), (idx_x, idx_y), draw_col, thickness)
                        else:
                            cv2.line(canvas, (xp[hidx], yp[hidx]), (idx_x, idx_y), draw_col, thickness)
                        xp[hidx], yp[hidx] = idx_x, idx_y
                    else:
                        xp[hidx], yp[hidx] = 0, 0

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # smooth wheel_scale_current towards target
    wheel_scale_current += (wheel_scale_target - wheel_scale_current) * 0.22
    if abs(wheel_scale_target - wheel_scale_current) < 0.01 and wheel_scale_target==WHEEL_MIN_SCALE:
        wheel_scale_current = WHEEL_MIN_SCALE

    # place wheel (recompute with current scale)
    wheel_draw_size = int(WHEEL_BASE_RADIUS * 2 * wheel_scale_current)
    wheel_draw = cv2.resize(wheel_base, (wheel_draw_size, wheel_draw_size), interpolation=cv2.INTER_LINEAR)
    wx = W - wheel_center_margin - wheel_draw_size
    wy = wheel_center_margin
    if wy+wheel_draw_size <= H and wx >= 0:
        place_image_alpha(frame, wheel_draw, wx, wy)

    # merge canvas and frame
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)
    frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
    canvas_fg = cv2.bitwise_and(canvas, canvas, mask=mask)
    frame = cv2.add(frame_bg, canvas_fg)

    # draw bottom control bar
    draw_bottom_bar(frame, brush_size, eraser_size, mode, NEON_MODE)

    cv2.imshow("Air Canvas (Multi-hand, Wheel, Neon)", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break
    elif key == ord('c'):
        canvas = np.zeros_like(frame)
    elif key == ord('+') or key == ord('='):
        if mode == "Brush":
            brush_size = min(MAX_BRUSH, brush_size + 2)
        else:
            eraser_size = min(MAX_ERASER, eraser_size + 5)
    elif key == ord('-'):
        if mode == "Brush":
            brush_size = max(MIN_BRUSH, brush_size - 2)
        else:
            eraser_size = max(MIN_ERASER, eraser_size - 5)
    elif key == ord('e') or key == ord('E'):
        mode = "Eraser"
    elif key == ord('b') or key == ord('B'):
        mode = "Brush"
    elif key == ord('n') or key == ord('N'):
        NEON_MODE = not NEON_MODE

cap.release()
cv2.destroyAllWindows()