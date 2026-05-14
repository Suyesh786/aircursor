import cv2
import mediapipe as mp
import pyautogui          # still used for screen size only
import numpy as np
import time
from pynput.mouse import Controller as MouseController

# ══════════════════════════════════════════════════════════════
# SAFETY + SCREEN SETUP
# ══════════════════════════════════════════════════════════════

# pynput mouse — no internal delay unlike pyautogui.moveTo()
mouse = MouseController()

SCREEN_W, SCREEN_H = pyautogui.size()
print(f"🖥  Screen resolution: {SCREEN_W} x {SCREEN_H}")

# ══════════════════════════════════════════════════════════════
# SMOOTHING CONFIG — Exponential Moving Average (EMA)
# ══════════════════════════════════════════════════════════════
#
# EMA formula:  smooth = alpha * raw + (1 - alpha) * prev_smooth
#
# alpha = 1.0  → no smoothing, instant (jittery)
# alpha = 0.5  → balanced (default, feels responsive + smooth)
# alpha = 0.2  → very smooth but laggy
#
# EMA has ZERO history array overhead — single multiply per frame.
# Much lower latency than weighted-history approach.

EMA_ALPHA = 0.5   # tweak between 0.3–0.7 to taste
DEAD_ZONE = 6     # pixels — slightly higher = fewer micro-moves

# EMA state
ema_x = None
ema_y = None


def smooth_cursor(raw_x, raw_y):
    """
    EMA smoothing. First call seeds the filter at raw position (no startup lag).
    Returns smoothed (x, y) as ints.
    """
    global ema_x, ema_y

    if ema_x is None:
        ema_x, ema_y = float(raw_x), float(raw_y)
    else:
        ema_x = EMA_ALPHA * raw_x + (1.0 - EMA_ALPHA) * ema_x
        ema_y = EMA_ALPHA * raw_y + (1.0 - EMA_ALPHA) * ema_y

    return int(ema_x), int(ema_y)


def reset_smoothing():
    """Call on hand loss or state change to avoid cursor snapping."""
    global ema_x, ema_y
    ema_x = None
    ema_y = None


# ══════════════════════════════════════════════════════════════
# GESTURE STATE MACHINE
# ══════════════════════════════════════════════════════════════
#
# States:
#   IDLE           — cursor does not move, waiting for activation gesture
#   CURSOR_ACTIVE  — cursor follows index fingertip
#   CURSOR_FROZEN  — cursor locked in place, ignores finger movement
#
# Transitions:
#   IDLE          → [index-only held 1s] → CURSOR_ACTIVE
#   CURSOR_ACTIVE → [thumbs-up instant]  → CURSOR_FROZEN
#   CURSOR_FROZEN → [index-only held 1s] → CURSOR_ACTIVE
#
# Future gesture slots (add detection fn + transition below):
#   pinch_click, right_click, scroll_up/down, fist_pause, wave_resume

STATE_IDLE           = "IDLE"
STATE_CURSOR_ACTIVE  = "CURSOR_ACTIVE"
STATE_CURSOR_FROZEN  = "CURSOR_FROZEN"

gesture_state = STATE_IDLE

# How long (seconds) the activation gesture must be held before state change
ACTIVATION_HOLD_SEC = 1.0

# Timestamp when the activation gesture was first detected this attempt
activation_start_time = None


# ══════════════════════════════════════════════════════════════
# FINGER STATE DETECTION
# ══════════════════════════════════════════════════════════════
#
# MediaPipe hand landmarks (21 points, 0-indexed):
#   4  = thumb tip          3  = thumb IP (inner joint)
#   8  = index tip          6  = index PIP (knuckle)
#   12 = middle tip        10  = middle PIP
#   16 = ring tip          14  = ring PIP
#   20 = pinky tip         18  = pinky PIP
#   0  = wrist
#
# Finger UP/DOWN logic:
#   Four fingers (index/middle/ring/pinky):
#     UP   = tip.y < PIP.y   (tip is ABOVE the knuckle in image coords)
#     DOWN = tip.y >= PIP.y
#   Thumb (special case — extends sideways, not vertically):
#     Compare tip.x vs IP.x relative to wrist side.
#     For a right hand (mirrored): thumb UP = tip.x < IP.x (tip left of IP)
#     We use wrist x to infer hand orientation for robustness.
#
# Why PIP (not MCP)?  PIP is mid-knuckle — gives better signal than base.
# Tip above PIP = finger extended. Tip below PIP = finger curled.

def get_finger_states(lm):
    """
    lm: list of 21 MediaPipe NormalizedLandmark objects.
    Returns dict: { 'thumb': bool, 'index': bool, 'middle': bool,
                    'ring': bool, 'pinky': bool }
    True = finger is UP / extended.
    """
    # Landmark indices
    WRIST      = 0
    THUMB_CMC  = 1
    THUMB_MCP  = 2
    THUMB_IP   = 3
    THUMB_TIP  = 4

    INDEX_MCP  = 5
    INDEX_PIP  = 6
    INDEX_TIP  = 8

    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_TIP = 12

    RING_MCP   = 13
    RING_PIP   = 14
    RING_TIP   = 16

    PINKY_MCP  = 17
    PINKY_PIP  = 18
    PINKY_TIP  = 20

    # ── Four fingers: UP = tip.y < PIP.y ──────────────────────
    index_up  = lm[INDEX_TIP].y  < lm[INDEX_PIP].y
    middle_up = lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y
    ring_up   = lm[RING_TIP].y   < lm[RING_PIP].y
    pinky_up  = lm[PINKY_TIP].y  < lm[PINKY_PIP].y

    # ── Thumb: compare tip.x vs IP.x, accounting for hand side ─
    # Wrist x vs index MCP x tells us if thumb is on the left or right
    thumb_is_left_of_hand = lm[WRIST].x > lm[INDEX_MCP].x
    if thumb_is_left_of_hand:
        # Left hand (or right hand showing back): thumb up = tip.x < IP.x
        thumb_up = lm[THUMB_TIP].x < lm[THUMB_IP].x
    else:
        # Right hand (palm facing camera): thumb up = tip.x > IP.x
        thumb_up = lm[THUMB_TIP].x > lm[THUMB_IP].x

    return {
        "thumb":  thumb_up,
        "index":  index_up,
        "middle": middle_up,
        "ring":   ring_up,
        "pinky":  pinky_up,
    }


# ══════════════════════════════════════════════════════════════
# GESTURE RECOGNIZERS
# ══════════════════════════════════════════════════════════════
#
# Each fn takes finger_states dict, returns bool.
# Add new gestures here as new fns — state machine below references them.

def is_cursor_mode_gesture(fs):
    """
    ☝️ Cursor Control Mode:
    Index UP, middle DOWN, ring DOWN, pinky DOWN.
    Thumb state ignored (natural resting position varies).
    """
    return (
        fs["index"]      == True  and
        fs["middle"]     == False and
        fs["ring"]       == False and
        fs["pinky"]      == False
    )


def is_freeze_gesture(fs):
    """
    👍 Freeze / Thumbs-Up:
    Thumb UP, all four fingers DOWN.
    """
    return (
        fs["thumb"]  == True  and
        fs["index"]  == False and
        fs["middle"] == False and
        fs["ring"]   == False and
        fs["pinky"]  == False
    )


# ── Future gesture stubs (implement detection + add transitions below) ──
# def is_pinch_click(fs, lm):   ...  # thumb tip close to index tip
# def is_right_click(fs):       ...  # index + middle up, rest down
# def is_scroll_up(fs):         ...  # index + middle + ring up
# def is_fist_pause(fs):        ...  # all fingers down + thumb in
# def is_wave_resume(lm, prev): ...  # horizontal velocity spike


# ══════════════════════════════════════════════════════════════
# MEDIAPIPE SETUP
# ══════════════════════════════════════════════════════════════

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
)

# ══════════════════════════════════════════════════════════════
# WEBCAM SETUP
# ══════════════════════════════════════════════════════════════

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("❌ Cannot open webcam.")
    print("   System Settings → Privacy & Security → Camera → allow Terminal")
    exit()

CAM_W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
CAM_H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"📷  Webcam resolution: {CAM_W} x {CAM_H}")
print(f"\n🖐  Gesture Control — Phase 3 (State Machine)")
print(f"   ☝️  Hold INDEX only for 1s  → Cursor Mode Active")
print(f"   👍  Thumbs-Up               → Freeze Cursor")
print(f"   Press Q to quit.\n")

last_x, last_y = SCREEN_W // 2, SCREEN_H // 2

# ══════════════════════════════════════════════════════════════
# FRAME SKIP CONFIG
# ══════════════════════════════════════════════════════════════
#
# MediaPipe inference is expensive. Running every frame at 640x480
# can drop to ~15 FPS on slower machines = choppy feel.
#
# Strategy: run MediaPipe every N frames, reuse last landmarks in between.
# cv2.imshow still runs every frame = smooth webcam preview.
#
# N=1 → every frame (slowest, most accurate)
# N=2 → skip every other frame (good balance, default)
# N=3 → faster machine response, slight gesture detection lag

MEDIAPIPE_EVERY_N_FRAMES = 2

frame_count          = 0
last_hand_landmarks  = None   # cached landmarks from last MediaPipe run

# ══════════════════════════════════════════════════════════════
# HUD HELPERS
# ══════════════════════════════════════════════════════════════

# State → (label text, BGR color)
STATE_HUD = {
    STATE_IDLE:          ("IDLE — Hold ☝️  1s to activate",   (180, 180, 180)),
    STATE_CURSOR_ACTIVE: ("Cursor Mode Active",                (0,   255, 0  )),
    STATE_CURSOR_FROZEN: ("Cursor Frozen — Hold ☝️  1s to resume", (0, 165, 255)),
}


def draw_hud(frame, state, display_x, display_y, activation_progress=0.0):
    """
    Draws status text, cursor coords, screen size, and activation progress bar.
    activation_progress: 0.0–1.0, shown only while holding activation gesture.
    """
    label, color = STATE_HUD[state]

    # State label
    cv2.putText(frame, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Cursor coords
    cv2.putText(frame, f"Cursor: ({display_x}, {display_y})", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

    # Screen size
    cv2.putText(frame, f"Screen: {SCREEN_W}x{SCREEN_H}", (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # Activation progress bar (only visible while charging up)
    if activation_progress > 0.0:
        bar_w  = int(200 * activation_progress)
        bar_x  = 10
        bar_y  = 105
        bar_h  = 12
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + 200, bar_y + bar_h), (80, 80, 80), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (0, 200, 255), -1)
        cv2.putText(frame, "Activating...", (bar_x, bar_y + bar_h + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)


# ══════════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════════

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Webcam read failed.")
        break

    frame_count += 1

    # Mirror frame (natural feel)
    frame = cv2.flip(frame, 1)

    # ── FRAME SKIP: only run MediaPipe every N frames ──────────
    # Display still happens every frame for smooth preview.
    run_mediapipe = (frame_count % MEDIAPIPE_EVERY_N_FRAMES == 0)

    if run_mediapipe:
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        # Cache latest landmark result (None if no hand)
        last_hand_landmarks = (
            results.multi_hand_landmarks[0]
            if results.multi_hand_landmarks else None
        )

    display_x, display_y = last_x, last_y
    activation_progress  = 0.0

    # ── HAND DETECTED (use cached landmarks) ──────────────────
    if last_hand_landmarks is not None:
        hand_landmarks = last_hand_landmarks

        # Draw full skeleton
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_styles.get_default_hand_landmarks_style(),
            mp_styles.get_default_hand_connections_style(),
        )

        lm = hand_landmarks.landmark
        fs = get_finger_states(lm)

        # ── INDEX FINGERTIP (landmark 8) ──────────────────────
        tip = lm[8]

        # Yellow dot on index fingertip in webcam feed
        tip_px = int(tip.x * CAM_W)
        tip_py = int(tip.y * CAM_H)
        cv2.circle(frame, (tip_px, tip_py), 12, (0, 255, 255), -1)

        # ══════════════════════════════════════════════════════
        # STATE MACHINE TRANSITIONS
        # ══════════════════════════════════════════════════════
        #
        # ACTIVATION TIMER:
        #   Gesture first seen → stamp time.
        #   Each frame: if still held AND elapsed >= 1s → transition.
        #   Gesture breaks → reset timer.

        if gesture_state in (STATE_IDLE, STATE_CURSOR_FROZEN):

            if is_cursor_mode_gesture(fs):
                if activation_start_time is None:
                    activation_start_time = time.time()

                elapsed = time.time() - activation_start_time
                activation_progress = min(elapsed / ACTIVATION_HOLD_SEC, 1.0)

                if elapsed >= ACTIVATION_HOLD_SEC:
                    gesture_state         = STATE_CURSOR_ACTIVE
                    activation_start_time = None
                    reset_smoothing()
                    print("✅ Cursor Mode Active")
            else:
                activation_start_time = None

        elif gesture_state == STATE_CURSOR_ACTIVE:

            if is_freeze_gesture(fs):
                gesture_state         = STATE_CURSOR_FROZEN
                activation_start_time = None
                reset_smoothing()
                print("🧊 Cursor Frozen")

            elif is_cursor_mode_gesture(fs):
                # ═══════════════════════════════════════════
                # CURSOR MOVE — sensitivity mapping + EMA
                # ═══════════════════════════════════════════
                FRAME_MARGIN_X = 0.25
                FRAME_MARGIN_Y = 0.25

                nx = (tip.x - FRAME_MARGIN_X) / (1 - 2 * FRAME_MARGIN_X)
                ny = (tip.y - FRAME_MARGIN_Y) / (1 - 2 * FRAME_MARGIN_Y)
                nx = max(0.0, min(1.0, nx))
                ny = max(0.0, min(1.0, ny))

                raw_x = int(nx * SCREEN_W)
                raw_y = int(ny * SCREEN_H)

                sx, sy = smooth_cursor(raw_x, raw_y)

                delta = np.hypot(sx - last_x, sy - last_y)
                if delta > DEAD_ZONE:
                    # pynput: direct OS mouse move, zero internal delay
                    mouse.position = (sx, sy)
                    last_x, last_y = sx, sy

                display_x, display_y = sx, sy

            else:
                # Unrecognised gesture — hold position, reset EMA
                reset_smoothing()

    # ── NO HAND ───────────────────────────────────────────────
    else:
        reset_smoothing()
        activation_start_time = None
        # State persists — cursor stays frozen / idle on hand loss

    # ── HUD ───────────────────────────────────────────────────
    draw_hud(frame, gesture_state, display_x, display_y, activation_progress)

    cv2.imshow("Gesture Control — Phase 3", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("👋 Exiting.")
        break

# ══════════════════════════════════════════════════════════════
# CLEANUP
# ══════════════════════════════════════════════════════════════

cap.release()
cv2.destroyAllWindows()
hands.close()