import cv2
import mediapipe as mp
import numpy as np
import time

# -------------------------
# LOAD IMAGES
# -------------------------
star_img = cv2.imread("star.png", cv2.IMREAD_UNCHANGED)
apple_img = cv2.imread("apple.png", cv2.IMREAD_UNCHANGED)
car_img = cv2.imread("car.png", cv2.IMREAD_UNCHANGED)

star_img = cv2.resize(star_img, (70, 70))
apple_img = cv2.resize(apple_img, (60, 60))
car_img = cv2.resize(car_img, (80, 50))

# -------------------------
# OVERLAY FUNCTION
# -------------------------
def overlay_image(bg, overlay, x, y):
    h, w = overlay.shape[:2]
    for i in range(h):
        for j in range(w):
            alpha = overlay[i, j][3] / 255.0
            if alpha > 0:
                bg_y = y + i - h // 2
                bg_x = x + j - w // 2
                if 0 <= bg_y < bg.shape[0] and 0 <= bg_x < bg.shape[1]:
                    bg[bg_y, bg_x] = (
                        alpha * overlay[i, j][:3] +
                        (1 - alpha) * bg[bg_y, bg_x]
                    )

# -------------------------
# HAND TRACKING
# ------------------------- 
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(1)

cv2.namedWindow("Focus Trail Game", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Focus Trail Game", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# -------------------------
# VARIABLES
# -------------------------

state = "menu"
score = 0
penalty = 0
focus_start_time = None
focus_duration = 0
start_time = 0
game_duration = 30
trail_points = []

# -------------------------
# MAIN LOOP
# -------------------------

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    # ---------------- GAME AREA BOX ----------------

    game_top = 100
    game_bottom = h - 50
    game_left = 50
    game_right = w - 50

    # ---------------- MENU ----------------

    if state == "menu":
        img[:] = 0

        def center_text(text, y, scale, color, thickness):
            size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
            x = (w - size[0]) // 2
            cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)

        center_text("FOCUS TRAIL GAME", 200, 1.5, (0,255,255), 3)
        center_text("Follow the STAR using your finger", 300, 0.8, (255,255,255), 2)
        center_text("Avoid distractions (apple & car)", 350, 0.8, (255,255,255), 2)
        center_text("Press S to Start", 450, 1, (0,255,0), 2)

        cv2.imshow("Focus Trail Game", img)
        key = cv2.waitKey(1)

        if key == ord('s'):
            state = "game"
            start_time = time.time()
            score = 0
            penalty = 0
            focus_duration = 0
            trail_points = []

            target_x, target_y = w//2, h//2
            d1_x, d1_y = w//3, h//2
            d2_x, d2_y = 2*w//3, h//2

            dx, dy = 4, 3
            d1_dx, d1_dy = 3, 2
            d2_dx, d2_dy = -2, 3

        elif key == 27:
            break

        continue

    # ---------------- GAME ----------------
    
    if state == "game":

        img = cv2.GaussianBlur(img, (7,7), 0)

        # Draw game box
        cv2.rectangle(img, (game_left, game_top), (game_right, game_bottom), (255,255,255), 2)

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        finger_x, finger_y = None, None

        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                lm = handLms.landmark
                finger_x = int(lm[8].x * w)
                finger_y = int(lm[8].y * h)

                # Clamp finger inside box
                finger_x = max(game_left, min(finger_x, game_right))
                finger_y = max(game_top, min(finger_y, game_bottom))

                cv2.circle(img, (finger_x, finger_y), 8, (0,255,0), -1)

        # Trail
        if finger_x is not None:
            trail_points.append((finger_x, finger_y))
            if len(trail_points) > 15:
                trail_points.pop(0)

        for i in range(1, len(trail_points)):
            cv2.line(img, trail_points[i-1], trail_points[i], (0,255,255), 3)

        # Object sizes
        star_h, star_w = star_img.shape[:2]
        apple_h, apple_w = apple_img.shape[:2]
        car_h, car_w = car_img.shape[:2]

        # ---------------- MOVEMENT INSIDE BOX ----------------

        # TARGET
        target_x += dx
        target_y += dy
        if target_x < game_left + star_w//2 or target_x > game_right - star_w//2:
            dx *= -1
        if target_y < game_top + star_h//2 or target_y > game_bottom - star_h//2:
            dy *= -1

        # APPLE
        d1_x += d1_dx
        d1_y += d1_dy
        if d1_x < game_left + apple_w//2 or d1_x > game_right - apple_w//2:
            d1_dx *= -1
        if d1_y < game_top + apple_h//2 or d1_y > game_bottom - apple_h//2:
            d1_dy *= -1

        # CAR
        d2_x += d2_dx
        d2_y += d2_dy
        if d2_x < game_left + car_w//2 or d2_x > game_right - car_w//2:
            d2_dx *= -1
        if d2_y < game_top + car_h//2 or d2_y > game_bottom - car_h//2:
            d2_dy *= -1

        # DRAW OBJECTS
        overlay_image(img, star_img, target_x, target_y)
        overlay_image(img, apple_img, d1_x, d1_y)
        overlay_image(img, car_img, d2_x, d2_y)

        # SCORING
        if finger_x is not None:
            dist = np.sqrt((finger_x - target_x)**2 + (finger_y - target_y)**2)

            if dist < 50:
                focus_duration += 0.03
                score += 0.2

            for dx_, dy_ in [(d1_x, d1_y), (d2_x, d2_y)]:
                d = np.sqrt((finger_x - dx_)**2 + (finger_y - dy_)**2)
                if d < 40:
                    score -= 0.5
                    penalty += 1

        # TIMER
        elapsed = int(time.time() - start_time)
        remaining = game_duration - elapsed

        # UI
        cv2.rectangle(img, (0, 0), (w, 80), (0, 0, 0), -1)

        cv2.putText(img, f"Score: {int(score)}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)

        cv2.putText(img, f"Time: {remaining}", (w//3, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)

        cv2.putText(img, f"Focus: {int(focus_duration)}s", (w//2 + 50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

        if remaining <= 0:
            state = "report"

        cv2.imshow("Focus Trail Game", img)

    # ---------------- REPORT ----------------
    if state == "report":
        img[:] = 0

        accuracy = max(0, (score / (score + penalty + 1)) * 100)

        if accuracy > 80:
            level = "Excellent Focus"
        elif accuracy > 60:
            level = "Good Attention"
        else:
            level = "Needs Improvement"

        def center_text(text, y, scale, color, thickness):
            size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
            x = (w - size[0]) // 2
            cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)

        center_text("FOCUS REPORT", 150, 1.5, (0,255,255), 3)
        center_text(f"Score: {int(score)}", 250, 1, (255,255,255), 2)
        center_text(f"Focus Time: {int(focus_duration)} sec", 300, 1, (255,255,255), 2)
        center_text(f"Accuracy: {int(accuracy)}%", 350, 1, (255,255,255), 2)
        center_text(f"Result: {level}", 420, 1.2, (0,255,0), 3)

        center_text("Press R to Restart | ESC to Exit", 500, 0.8, (200,200,200), 2)

        cv2.imshow("Focus Trail Game", img)

        key = cv2.waitKey(1)
        if key == ord('r'):
            state = "menu"
        elif key == 27:
            break

        continue

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()