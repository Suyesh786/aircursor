import cv2
import mediapipe as mp
import pyautogui          # still used for screen size only
import numpy as np
import time
import math
import subprocess
import threading
from pynput.mouse import Controller as MouseController, Button

# ══════════════════════════════════════════════════════════════
# SAFETY + SCREEN SETUP
# ══════════════════════════════════════════════════════════════

mouse = MouseController()

# macOS: pynput needs Accessibility permission to control mouse.
# If clicks don't work: System Settings → Privacy & Security → Accessibility → add Terminal/Python.
try:
    _test_pos = mouse.position
    print(f"✅ Mouse control OK (pos: {_test_pos})")
except Exception as e:
    print(f"⚠️  Mouse access error: {e}")
    print("   → macOS: grant Accessibility permission to Terminal in System Settings")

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

EMA_ALPHA = 0.5
DEAD_ZONE = 6

ema_x = None
ema_y = None


def smooth_cursor(raw_x, raw_y):
    global ema_x, ema_y
    if ema_x is None:
        ema_x, ema_y = float(raw_x), float(raw_y)
    else:
        ema_x = EMA_ALPHA * raw_x + (1.0 - EMA_ALPHA) * ema_x
        ema_y = EMA_ALPHA * raw_y + (1.0 - EMA_ALPHA) * ema_y
    return int(ema_x), int(ema_y)


def reset_smoothing():
    global ema_x, ema_y
    ema_x = None
    ema_y = None


# ══════════════════════════════════════════════════════════════
# INTERACTION STATE MACHINE
# ══════════════════════════════════════════════════════════════
#
# TWO-HAND ARCHITECTURE:
#   RIGHT HAND → Navigation Layer (cursor, click, drag)
#   LEFT HAND  → System Control Layer (volume, brightness, pause)
#
# Global interaction states:
#   IDLE             — no active gesture mode
#   CURSOR_MOVE      — right hand index-only, cursor following
#   CLICK_PENDING    — right hand pinch phase 1 (click armed)
#   DRAG_ACTIVE      — right hand pinch held to phase 2, mouseDown
#   VOLUME_MODE      — left hand index+thumb pinch active
#   BRIGHTNESS_MODE  — left hand middle+thumb pinch active
#   SYSTEM_PAUSED    — left hand thumbs-up, everything frozen
#
# INTERACTION LOCKING:
#   The moment any mode becomes active, a global lock engages.
#   All other gestures are ignored until the active mode releases.
#   This prevents conflicts, accidental triggers, and mode chaos.
#
# Right-hand sub-states (navigation layer detail):
#   PINCH_STARTED — pinch detected, cursor locked, phase 1 timer
#   CLICK_ARMED   — phase 1 done, release = click
#   DRAG_PENDING  — phase 2 timer running
#   DRAG_ACTIVE   — mouseDown held

# ── Global interaction state (single source of truth) ─────────
STATE_IDLE            = "IDLE"
STATE_CURSOR_MOVE     = "CURSOR_MOVE"
STATE_PINCH_STARTED   = "PINCH_STARTED"
STATE_CLICK_ARMED     = "CLICK_ARMED"
STATE_DRAG_PENDING    = "DRAG_PENDING"
STATE_DRAG_ACTIVE     = "DRAG_ACTIVE"
STATE_VOLUME_MODE     = "VOLUME_MODE"
STATE_BRIGHTNESS_MODE = "BRIGHTNESS_MODE"
STATE_SYSTEM_PAUSED   = "SYSTEM_PAUSED"

# Legacy aliases kept for HUD / backward compat
STATE_CURSOR_ACTIVE  = STATE_CURSOR_MOVE
STATE_CURSOR_FROZEN  = STATE_SYSTEM_PAUSED

interaction_state = STATE_IDLE   # ← the ONE global lock

# ══════════════════════════════════════════════════════════════
# INTERACTION LOCKING HELPERS
# ══════════════════════════════════════════════════════════════

# Navigation states — owned by right hand
NAV_STATES = {
    STATE_CURSOR_MOVE,
    STATE_PINCH_STARTED,
    STATE_CLICK_ARMED,
    STATE_DRAG_PENDING,
    STATE_DRAG_ACTIVE,
}

# System states — owned by left hand
SYSTEM_STATES = {
    STATE_VOLUME_MODE,
    STATE_BRIGHTNESS_MODE,
    STATE_SYSTEM_PAUSED,
}


def system_locked():
    """Returns True if a system (left-hand) mode is active."""
    return interaction_state in SYSTEM_STATES


def nav_locked():
    """Returns True if a navigation (right-hand) mode is active."""
    return interaction_state in NAV_STATES


# ══════════════════════════════════════════════════════════════
# RIGHT-HAND NAVIGATION STATE
# ══════════════════════════════════════════════════════════════

ACTIVATION_HOLD_SEC = 1.0
activation_start_time = None

# Pinch timing
PINCH_PHASE1_SEC = 0.40   # click confirmation window
PINCH_PHASE2_SEC = 0.50   # additional for drag (total 0.90s)

# ── FIX 1: Hysteresis thresholds ──────────────────────────────
# Old code used a single PINCH_THRESHOLD = 0.06 for both enter and exit.
# Problem: finger distance naturally varies ±0.01–0.02 during held drag
# (fatigue, slight spread) → single threshold crossed both ways → false release.
#
# Solution: split into two thresholds.
#   ENTER = tighter  → must really close fingers to start a pinch
#   EXIT  = looser   → must really open fingers to end a drag
# This "hysteresis band" between 0.055 and 0.085 absorbs natural jitter.
PINCH_THRESHOLD_ENTER = 0.055   # normalized thumb-index distance to START pinch
PINCH_THRESHOLD_EXIT  = 0.085   # normalized thumb-index distance to END pinch (drag only)

PHASE1_COLOR     = (0, 230, 255)    # cyan
PHASE2_COLOR     = (80, 60, 255)    # orange-red
PHASE_DONE_COLOR = (50, 255, 120)   # green flash

pinch_start_time  = None
pinch_lock_x      = 0
pinch_lock_y      = 0
drag_is_active    = False

flash_end_time    = 0.0

# Cursor debounce (release locking)
CURSOR_DEBOUNCE_FRAMES = 3
cursor_valid_streak    = 0
cursor_invalid_streak  = 0
cursor_move_enabled    = False

last_x, last_y         = SCREEN_W // 2, SCREEN_H // 2
last_stable_x          = SCREEN_W // 2
last_stable_y          = SCREEN_H // 2

display_x, display_y   = SCREEN_W // 2, SCREEN_H // 2

# ── FIX 2: Consecutive-frame release guard ─────────────────────
# Old code: single frame of "not pinching" → immediate mouseUp.
# Problem: MediaPipe landmark jitter can produce 1–2 frames of bad distance
# even during a solid held pinch → drag drops unexpectedly.
#
# Solution: require N consecutive open frames before releasing.
# During the count, drag continues normally. A noise spike (1–2 frames)
# resets the streak and drag never drops.
# The HUD shows a blue bar so you can see the guard counting.
DRAG_RELEASE_FRAMES_NEEDED = 4   # consecutive open frames needed to confirm release
drag_open_streak           = 0   # current consecutive open-frame count

# ══════════════════════════════════════════════════════════════
# LEFT-HAND SYSTEM CONTROL STATE
# ══════════════════════════════════════════════════════════════

# Volume / brightness — relative delta tracking
#   We track the Y position when mode enters, then compute deltas
#   from that anchor. This feels like dragging a slider, not absolute.

SYSTEM_Y_ANCHOR   = None   # Y landmark at mode entry
SYSTEM_LAST_Y     = None   # previous frame Y for delta smoothing

# Cooldown between system events (seconds) — prevents rapid-fire jumps
SYSTEM_EVENT_COOLDOWN = 0.15
last_system_event_time = 0.0

# Sensitivity: normalized Y units per "tick"
SYSTEM_Y_THRESHOLD = 0.018   # minimum delta to trigger a step

# Smoothing accumulator for sub-threshold movement
system_delta_accum = 0.0

# Middle+thumb pinch threshold (slightly looser than index pinch)
MIDDLE_PINCH_THRESHOLD = 0.07


# ══════════════════════════════════════════════════════════════
# SYSTEM CONTROL FUNCTIONS
# ══════════════════════════════════════════════════════════════
#
# Platform adapters for volume / brightness.
# Swap internals for your OS (Linux / macOS / Windows).

def set_volume_delta(delta_steps):
    """
    Adjust system volume by delta_steps (macOS).
    delta_steps > 0 = louder, < 0 = quieter.
    Volume is 0-100 in osascript. Each step = 5 units.
    """
    vol_change = int(delta_steps * 5)
    try:
        subprocess.run(
            ["osascript", "-e",
             f"set volume output volume (output volume of (get volume settings) + {vol_change})"],
            check=False, capture_output=True
        )
    except FileNotFoundError:
        pass


def set_brightness_delta(delta_steps):
    """
    Adjust screen brightness by delta_steps (macOS).
    delta_steps > 0 = brighter, < 0 = dimmer.

    Uses shift+option+F2/F1 via osascript (works on macOS 14+).
    Key code 120 = F2 (brightness up), 122 = F1 (brightness down).
    """
    try:
        key_code = "144" if delta_steps > 0 else "145"
        subprocess.run(
            ["osascript", "-e",
             f'tell application "System Events"\n    key code {key_code}\nend tell'],
            check=False, capture_output=True
        )
    except FileNotFoundError:
        pass


# ══════════════════════════════════════════════════════════════
# FINGER STATE DETECTION
# ══════════════════════════════════════════════════════════════

def get_finger_states(lm):
    WRIST      = 0
    THUMB_IP   = 3
    THUMB_TIP  = 4
    INDEX_MCP  = 5
    INDEX_PIP  = 6
    INDEX_TIP  = 8
    MIDDLE_PIP = 10
    MIDDLE_TIP = 12
    RING_PIP   = 14
    RING_TIP   = 16
    PINKY_PIP  = 18
    PINKY_TIP  = 20

    index_up  = lm[INDEX_TIP].y  < lm[INDEX_PIP].y
    middle_up = lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y
    ring_up   = lm[RING_TIP].y   < lm[RING_PIP].y
    pinky_up  = lm[PINKY_TIP].y  < lm[PINKY_PIP].y

    thumb_is_left_of_hand = lm[WRIST].x > lm[INDEX_MCP].x
    if thumb_is_left_of_hand:
        thumb_up = lm[THUMB_TIP].x < lm[THUMB_IP].x
    else:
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

# ── RIGHT HAND gestures ───────────────────────────────────────

def is_cursor_mode_gesture(fs):
    """☝️ Index only → cursor control."""
    return (
        fs["index"]  == True  and
        fs["middle"] == False and
        fs["ring"]   == False and
        fs["pinky"]  == False
    )


def is_index_thumb_pinch(lm, exiting=False):
    """
    🤏 Index + thumb pinch (right hand → click/drag).
    Returns (bool, float) — (is_pinching, distance).

    FIX 1 — Hysteresis:
      exiting=False (default) → use ENTER threshold (tighter, 0.055)
      exiting=True            → use EXIT  threshold (looser,  0.085)
    During DRAG_ACTIVE, always call with exiting=True so normal finger
    spread during drag doesn't trigger a false release.
    """
    tx, ty = lm[4].x, lm[4].y
    ix, iy = lm[8].x, lm[8].y
    dist   = math.hypot(tx - ix, ty - iy)
    threshold = PINCH_THRESHOLD_EXIT if exiting else PINCH_THRESHOLD_ENTER
    return dist < threshold, dist


# Keep old name as alias — right-hand click/drag uses this
is_pinch_gesture = is_index_thumb_pinch


# ── LEFT HAND gestures ────────────────────────────────────────

def is_thumbs_up(fs):
    """👍 Thumb up, all fingers down → pause/freeze."""
    return (
        fs["thumb"]  == True  and
        fs["index"]  == False and
        fs["middle"] == False and
        fs["ring"]   == False and
        fs["pinky"]  == False
    )


def is_left_index_thumb_pinch(lm):
    """
    🤏 Index + thumb pinch (left hand → VOLUME).
    Same threshold as right-hand pinch.
    Returns (bool, float).
    """
    tx, ty = lm[4].x, lm[4].y
    ix, iy = lm[8].x, lm[8].y
    dist   = math.hypot(tx - ix, ty - iy)
    return dist < PINCH_THRESHOLD_ENTER, dist


def is_middle_thumb_pinch(lm):
    """
    🤏 Middle + thumb pinch (left hand → BRIGHTNESS).
    Uses landmark 12 (middle tip) vs landmark 4 (thumb tip).
    Returns (bool, float).
    """
    tx, ty  = lm[4].x,  lm[4].y
    mx, my  = lm[12].x, lm[12].y
    dist    = math.hypot(tx - mx, ty - my)
    return dist < MIDDLE_PINCH_THRESHOLD, dist


# ══════════════════════════════════════════════════════════════
# CURSOR OVERLAY SYSTEM — Tkinter transparent window
# ══════════════════════════════════════════════════════════════
#
# ARCHITECTURE:
#   A fullscreen transparent Tkinter window lives always-on-top.
#   It owns a single Canvas that covers the entire screen.
#   The gesture loop writes to overlay_state (a plain dict) each
#   frame. The Tkinter event loop reads overlay_state every 16ms
#   (~60 fps) and redraws only the canvas items it needs.
#
# COORDINATE SYSTEM:
#   All positions in overlay_state are REAL SCREEN COORDINATES
#   (pixels, origin top-left). The overlay reads mouse.position
#   directly so it always follows the OS cursor — never webcam
#   or landmark coordinates.
#
# TRANSPARENCY:
#   The root window background color is set to a chroma-key
#   string (e.g. "#010101"). wm_attributes("-transparentcolor")
#   punches that color fully transparent on macOS / Windows.
#   On Linux (X11) use wm_attributes("-alpha", 0.0) on the root
#   and draw only on canvas items (canvas bg = transparent).
#
# CLICK-THROUGH:
#   wm_attributes("-topmost", True) keeps window above all others.
#   Input events fall through because the window has no widgets
#   that capture focus; overrideredirect removes the title bar.
#
# CURSOR OFFSET:
#   The circle is drawn OVERLAY_Y_OFFSET pixels above the cursor.
#   Centered horizontally on cursor X.

import platform

# ── cv2-based pinch overlay (replaces broken Tkinter transparent window) ──
# Drawn directly into webcam frame — zero input blocking on macOS.

OVERLAY_RADIUS = 28
OVERLAY_THICK  = 4

# Shared overlay state — written by gesture logic, read by draw_pinch_overlay()
overlay_state = {
    "visible":   False,
    "phase":     1,
    "progress":  0.0,
    "flash":     False,
    "phase1_bg": False,
    # webcam pixel coords of index fingertip (set each frame)
    "tip_px":    0,
    "tip_py":    0,
}


def draw_pinch_overlay(frame):
    """
    Draw pinch progress arc into the cv2 webcam frame.
    Centered on the index fingertip pixel position.
    Called once per frame from the main cv2 loop.
    """
    state = overlay_state
    if not state["visible"]:
        return

    cx = state["tip_px"]
    cy = state["tip_py"] - OVERLAY_RADIUS - 10   # slightly above tip

    phase     = state["phase"]
    progress  = state["progress"]
    flash     = state["flash"]
    phase1_bg = state["phase1_bg"]
    r         = OVERLAY_RADIUS

    color = PHASE1_COLOR if phase == 1 else PHASE2_COLOR
    if flash:
        color = PHASE_DONE_COLOR

    # dim background ring
    cv2.circle(frame, (cx, cy), r, (60, 60, 60), OVERLAY_THICK)

    if flash:
        cv2.circle(frame, (cx, cy), r,     color, OVERLAY_THICK + 2)
        cv2.circle(frame, (cx, cy), r + 6, color, 2)
        return

    if progress <= 0.0:
        return

    # phase-1 full ring behind phase-2 (dim cyan)
    if phase1_bg:
        cv2.ellipse(frame, (cx, cy), (r, r), -90, 0, 360, PHASE1_COLOR, OVERLAY_THICK)

    sweep = int(360 * progress)

    # glow arc (slightly larger, thinner)
    cv2.ellipse(frame, (cx, cy), (r + 6, r + 6), -90, 0, sweep, color, 2)

    # main arc
    cv2.ellipse(frame, (cx, cy), (r, r), -90, 0, sweep, color, OVERLAY_THICK)

    # center dot
    dot_r = 4 if phase == 1 else 6
    cv2.circle(frame, (cx, cy), dot_r, color, -1)

    # label
    label = "CLICK" if phase == 1 else "DRAG"
    cv2.putText(frame, label, (cx - 18, cy + r + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def set_overlay(visible, phase=1, progress=0.0, flash=False, phase1_bg=False):
    """
    Update the shared overlay state.
    Called by gesture logic each frame — replaces all cv2.circle()
    pinch-circle calls. Thread-safe for single-writer usage.
    """
    overlay_state["visible"]   = visible
    overlay_state["phase"]     = phase
    overlay_state["progress"]  = progress
    overlay_state["flash"]     = flash
    overlay_state["phase1_bg"] = phase1_bg


def hide_overlay():
    """Convenience: hide the overlay immediately."""
    overlay_state["visible"] = False


# ══════════════════════════════════════════════════════════════
# SYSTEM MODE OVERLAY  (drawn into webcam frame — unchanged)
# ══════════════════════════════════════════════════════════════

def draw_system_mode_overlay(frame, mode_label, color, hand_y_norm):
    """
    Vertical slider bar on the right side of frame.
    Shows current system mode (Volume / Brightness) + level indicator.
    hand_y_norm: 0.0 (top) to 1.0 (bottom)
    """
    BAR_X     = frame.shape[1] - 50
    BAR_TOP   = 60
    BAR_BOTTOM = frame.shape[0] - 60
    BAR_H     = BAR_BOTTOM - BAR_TOP
    BAR_W     = 14

    # Track bar background
    cv2.rectangle(frame, (BAR_X, BAR_TOP), (BAR_X + BAR_W, BAR_BOTTOM),
                  (60, 60, 60), -1)

    # Fill level: invert Y so top = high, bottom = low
    level    = 1.0 - np.clip(hand_y_norm, 0.0, 1.0)
    fill_top = int(BAR_TOP + BAR_H * (1.0 - level))
    cv2.rectangle(frame, (BAR_X, fill_top), (BAR_X + BAR_W, BAR_BOTTOM),
                  color, -1)

    # Marker line at current position
    marker_y = int(BAR_TOP + BAR_H * hand_y_norm)
    cv2.line(frame, (BAR_X - 6, marker_y),
             (BAR_X + BAR_W + 6, marker_y), (255, 255, 255), 2)

    # Mode label
    cv2.putText(frame, mode_label,
                (BAR_X - 30, BAR_TOP - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════
# MEDIAPIPE SETUP — TWO HANDS
# ══════════════════════════════════════════════════════════════

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,              # ← two hands tracked simultaneously
    model_complexity=0,           # 0 = lite (fast), 1 = full (slow) — 0 fine for gestures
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
    exit()

CAM_W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
CAM_H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"📷  Webcam: {CAM_W} x {CAM_H}")
print(f"\n🖐  Gesture Control — Phase 5 (Two-Hand Interaction)")
print(f"")
print(f"  RIGHT HAND — Navigation")
print(f"   ☝️  Index only (hold 1s)     → Cursor Mode")
print(f"   🤏  Pinch (index+thumb)      → Click / Drag")
print(f"       Hold 0.4s → CLICK on release")
print(f"       Hold 0.9s → DRAG (mouseDown)")
print(f"")
print(f"  LEFT HAND — System Control")
print(f"   👍  Thumbs-Up               → Pause / Freeze")
print(f"   🤏  Pinch (index+thumb)      → Volume (move up/down)")
print(f"   🤏  Pinch (middle+thumb)     → Brightness (move up/down)")
print(f"")
print(f"  DRAG FIXES ACTIVE:")
print(f"   Fix 1 — Hysteresis: enter={PINCH_THRESHOLD_ENTER}, exit={PINCH_THRESHOLD_EXIT}")
print(f"   Fix 2 — Release guard: {DRAG_RELEASE_FRAMES_NEEDED} consecutive open frames to drop")
print(f"   Fix 3 — Midpoint tracking: thumb+index midpoint used during drag")
print(f"")
print(f"   Press Q to quit.\n")

# ══════════════════════════════════════════════════════════════
# FRAME SKIP CONFIG
# ══════════════════════════════════════════════════════════════

MEDIAPIPE_EVERY_N_FRAMES = 3
frame_count          = 0
last_results         = None   # cached MediaPipe results

# ══════════════════════════════════════════════════════════════
# SENSITIVITY MAPPING
# ══════════════════════════════════════════════════════════════

FRAME_MARGIN_X = 0.25
FRAME_MARGIN_Y = 0.25


def tip_to_screen(tip):
    """Maps index fingertip landmark to screen (x, y)."""
    nx = (tip.x - FRAME_MARGIN_X) / (1 - 2 * FRAME_MARGIN_X)
    ny = (tip.y - FRAME_MARGIN_Y) / (1 - 2 * FRAME_MARGIN_Y)
    nx = max(0.0, min(1.0, nx))
    ny = max(0.0, min(1.0, ny))
    return int(nx * SCREEN_W), int(ny * SCREEN_H)


# ══════════════════════════════════════════════════════════════
# HUD  (webcam layer — state text only, no pinch circle)
# ══════════════════════════════════════════════════════════════

STATE_HUD = {
    STATE_IDLE:            ("IDLE — Hold ☝️  1s (right) to activate",     (180, 180, 180)),
    STATE_CURSOR_MOVE:     ("Cursor Mode Active",                          (0,   255, 0  )),
    STATE_CURSOR_FROZEN:   ("PAUSED — Thumbs-up again to resume",          (0,   165, 255)),
    STATE_PINCH_STARTED:   ("Pinch — Hold for CLICK",                      (0,   230, 255)),
    STATE_CLICK_ARMED:     ("Pinch — Release = CLICK | Hold = DRAG",       (80,  60,  255)),
    STATE_DRAG_PENDING:    ("Drag Arming...",                               (80,  60,  255)),
    STATE_DRAG_ACTIVE:     ("DRAG ACTIVE — Release to drop",               (50,  255, 120)),
    STATE_VOLUME_MODE:     ("VOLUME — Move hand up/down",                  (255, 200, 0  )),
    STATE_BRIGHTNESS_MODE: ("BRIGHTNESS — Move hand up/down",              (0,   200, 255)),
    STATE_SYSTEM_PAUSED:   ("⏸  SYSTEM PAUSED",                           (100, 100, 255)),
}


def draw_hud(frame, state, disp_x, disp_y, activation_progress=0.0):
    """Draw state text + cursor coords into the webcam frame only."""
    label, color = STATE_HUD.get(state, ("Unknown", (255, 255, 255)))

    cv2.putText(frame, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    cv2.putText(frame, f"Cursor: ({disp_x}, {disp_y})", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
    cv2.putText(frame, f"Screen: {SCREEN_W}x{SCREEN_H}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)

    # FIX 2 visual: show release-guard countdown as a blue bar during DRAG_ACTIVE
    # so you can see the guard working (and tune DRAG_RELEASE_FRAMES_NEEDED).
    if state == STATE_DRAG_ACTIVE and drag_open_streak > 0:
        streak_pct = drag_open_streak / DRAG_RELEASE_FRAMES_NEEDED
        bar_w = int(150 * streak_pct)
        bx, by, bh = 10, 98, 8
        cv2.rectangle(frame, (bx, by), (bx + 150, by + bh), (80, 30, 30), -1)
        cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bh), (0, 80, 255), -1)
        cv2.putText(frame, "Release guard...", (bx, by + bh + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 80, 255), 1)

    if activation_progress > 0.0:
        bar_w = int(200 * activation_progress)
        bx, by, bh = 10, 98, 10
        cv2.rectangle(frame, (bx, by), (bx + 200, by + bh), (80, 80, 80), -1)
        cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bh), (0, 200, 255), -1)
        cv2.putText(frame, "Activating...", (bx, by + bh + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1)


# ══════════════════════════════════════════════════════════════
# HAND PARSING HELPER
# ══════════════════════════════════════════════════════════════

def parse_hands(results):
    """
    Extract left and right hand landmarks from MediaPipe results.

    Uses handedness.classification[0].label — "Left" or "Right".
    MediaPipe labels from the MODEL'S perspective (mirrored camera):
      label == "Right" → user's right hand (after cv2.flip)
      label == "Left"  → user's left hand

    Returns:
        right_lm : landmark list for right hand, or None
        left_lm  : landmark list for left hand, or None
    """
    right_lm = None
    left_lm  = None

    if not results or not results.multi_hand_landmarks:
        return right_lm, left_lm

    for hand_landmarks, handedness in zip(
        results.multi_hand_landmarks,
        results.multi_handedness
    ):
        label = handedness.classification[0].label   # "Left" or "Right"
        if label == "Right":
            right_lm = hand_landmarks.landmark
        elif label == "Left":
            left_lm = hand_landmarks.landmark

    return right_lm, left_lm


# ══════════════════════════════════════════════════════════════
# LEFT-HAND SYSTEM CONTROL LOGIC
# ══════════════════════════════════════════════════════════════

def handle_left_hand(left_lm, frame, now):
    """
    Process left hand gestures.
    Owns: SYSTEM_PAUSED, VOLUME_MODE, BRIGHTNESS_MODE.

    Returns True if a system mode was entered/active (blocks nav input).

    Interaction locking:
        - If nav is locked (right hand doing something), ignore left.
        - Once a system mode activates, it locks until pinch releases.
    """
    global interaction_state
    global SYSTEM_Y_ANCHOR, SYSTEM_LAST_Y, system_delta_accum
    global last_system_event_time

    # ── SYSTEM_PAUSED: any non-thumbsup → resume ──────────────
    if interaction_state == STATE_SYSTEM_PAUSED:
        fs = get_finger_states(left_lm)
        if not is_thumbs_up(fs):
            interaction_state = STATE_IDLE
            print("▶  System resumed")
        return True   # system still owns

    # ── VOLUME_MODE: index+thumb pinch held ───────────────────
    if interaction_state == STATE_VOLUME_MODE:
        pinching_vol, _ = is_left_index_thumb_pinch(left_lm)
        if not pinching_vol:
            # Pinch released → exit mode, unlock
            interaction_state  = STATE_IDLE
            SYSTEM_Y_ANCHOR    = None
            SYSTEM_LAST_Y      = None
            system_delta_accum = 0.0
            print("🔊 Volume mode exit")
        else:
            _process_system_slider(left_lm, frame, now,
                                   mode="volume",
                                   color=(255, 200, 0))
        return True

    # ── BRIGHTNESS_MODE: middle+thumb pinch held ──────────────
    if interaction_state == STATE_BRIGHTNESS_MODE:
        pinching_bri, _ = is_middle_thumb_pinch(left_lm)
        if not pinching_bri:
            interaction_state  = STATE_IDLE
            SYSTEM_Y_ANCHOR    = None
            SYSTEM_LAST_Y      = None
            system_delta_accum = 0.0
            print("☀️  Brightness mode exit")
        else:
            _process_system_slider(left_lm, frame, now,
                                   mode="brightness",
                                   color=(0, 200, 255))
        return True

    # ── IDLE: detect new left-hand gesture ───────────────────
    # Only enter if nav is NOT locked (no right-hand action in progress)
    if nav_locked():
        return False   # right hand busy, left hand standby

    fs = get_finger_states(left_lm)

    # Thumbs-up → pause everything
    if is_thumbs_up(fs):
        interaction_state = STATE_SYSTEM_PAUSED
        print("⏸  System Paused")
        return True

    # Index+thumb pinch → VOLUME_MODE
    pinching_vol, _ = is_left_index_thumb_pinch(left_lm)
    if pinching_vol:
        interaction_state  = STATE_VOLUME_MODE
        SYSTEM_Y_ANCHOR    = left_lm[8].y   # anchor at index tip Y
        SYSTEM_LAST_Y      = SYSTEM_Y_ANCHOR
        system_delta_accum = 0.0
        print("🔊 Volume mode enter")
        return True

    # Middle+thumb pinch → BRIGHTNESS_MODE
    pinching_bri, _ = is_middle_thumb_pinch(left_lm)
    if pinching_bri:
        interaction_state  = STATE_BRIGHTNESS_MODE
        SYSTEM_Y_ANCHOR    = left_lm[12].y  # anchor at middle tip Y
        SYSTEM_LAST_Y      = SYSTEM_Y_ANCHOR
        system_delta_accum = 0.0
        print("☀️  Brightness mode enter")
        return True

    return False


def _process_system_slider(left_lm, frame, now, mode, color):
    """
    Compute relative Y delta for volume/brightness control.
    Uses sub-threshold accumulation + cooldown to prevent jitter.

    mode: "volume" or "brightness"
    """
    global SYSTEM_LAST_Y, system_delta_accum, last_system_event_time

    # Pick reference landmark: index tip for volume, middle tip for brightness
    ref_y = left_lm[8].y if mode == "volume" else left_lm[12].y

    if SYSTEM_LAST_Y is None:
        SYSTEM_LAST_Y = ref_y
        return

    # Raw delta: negative = hand moved up = increase value
    raw_delta = SYSTEM_LAST_Y - ref_y
    SYSTEM_LAST_Y = ref_y

    # Accumulate sub-threshold motion
    system_delta_accum += raw_delta

    # Draw slider overlay into webcam frame
    draw_system_mode_overlay(frame, mode.upper(), color, ref_y)

    # Fire event if accumulated enough + cooldown elapsed
    if (abs(system_delta_accum) >= SYSTEM_Y_THRESHOLD and
            now - last_system_event_time >= SYSTEM_EVENT_COOLDOWN):

        steps = int(system_delta_accum / SYSTEM_Y_THRESHOLD)
        if steps != 0:
            if mode == "volume":
                set_volume_delta(steps)
                arrow = "🔊 ▲" if steps > 0 else "🔊 ▼"
                print(f"{arrow} Volume step: {steps:+d}")
            else:
                set_brightness_delta(steps)
                arrow = "☀️  ▲" if steps > 0 else "☀️  ▼"
                print(f"{arrow} Brightness step: {steps:+d}")

            last_system_event_time = now
            system_delta_accum     = 0.0   # reset after firing


# ══════════════════════════════════════════════════════════════
# RIGHT-HAND NAVIGATION LOGIC
# ══════════════════════════════════════════════════════════════

def handle_right_hand(right_lm, frame, now):
    """
    Process right hand gestures.
    Owns: CURSOR_MOVE, PINCH_STARTED, CLICK_ARMED, DRAG_ACTIVE.

    Blocked entirely if system_locked() == True.

    Pinch circle is NO LONGER drawn into the webcam frame.
    Instead, set_overlay() updates the Tkinter overlay layer which
    renders at the real OS cursor position above the cursor.
    """
    global interaction_state
    global activation_start_time
    global pinch_start_time, pinch_lock_x, pinch_lock_y
    global drag_is_active, flash_end_time
    global cursor_valid_streak, cursor_invalid_streak, cursor_move_enabled
    global last_x, last_y, last_stable_x, last_stable_y
    global display_x, display_y
    global drag_open_streak   # FIX 2

    # ── SYSTEM_PAUSED: hard block on all nav ──────────────────
    if interaction_state == STATE_SYSTEM_PAUSED:
        display_x, display_y = last_stable_x, last_stable_y
        hide_overlay()
        return

    # ── System mode active: nav blocked ───────────────────────
    if system_locked():
        display_x, display_y = last_stable_x, last_stable_y
        hide_overlay()
        return

    fs       = get_finger_states(right_lm)
    tip      = right_lm[8]   # index fingertip
    tip_px   = int(tip.x * CAM_W)
    tip_py   = int(tip.y * CAM_H)
    cv2.circle(frame, (tip_px, tip_py), 12, (0, 255, 255), -1)

    # FIX 1: use ENTER threshold for all non-drag pinch detection
    pinching, pinch_dist = is_pinch_gesture(right_lm, exiting=False)
    activation_progress  = 0.0

    # ── IDLE / SYSTEM_PAUSED: wait for cursor activation ──────
    if interaction_state == STATE_IDLE:

        hide_overlay()   # no circle during idle

        if is_cursor_mode_gesture(fs):
            if activation_start_time is None:
                activation_start_time = now

            elapsed             = now - activation_start_time
            activation_progress = min(elapsed / ACTIVATION_HOLD_SEC, 1.0)

            if elapsed >= ACTIVATION_HOLD_SEC:
                interaction_state     = STATE_CURSOR_MOVE
                activation_start_time = None
                cursor_move_enabled   = False
                cursor_valid_streak   = 0
                cursor_invalid_streak = 0
                last_stable_x         = last_x
                last_stable_y         = last_y
                reset_smoothing()
                print("✅ Cursor Mode Active")
        else:
            activation_start_time = None

        draw_hud(frame, interaction_state, display_x, display_y, activation_progress)
        return

    # ── CURSOR_MOVE: normal movement + pinch detection ────────
    if interaction_state == STATE_CURSOR_MOVE:

        hide_overlay()   # no circle while just moving

        if is_thumbs_up(fs):
            # Right-hand thumbs-up no longer handled here —
            # freeze/pause is now exclusive to LEFT hand.
            pass

        if pinching:
            # Pinch start → lock at last_stable (where cursor visually was).
            # DO NOT use live tip_to_screen() here: when index curls to meet
            # thumb, tip.y drops → maps to lower screen Y → cursor jumps down.
            # last_stable_x/y is the correct pre-pinch cursor position.
            pinch_lock_x          = last_stable_x
            pinch_lock_y          = last_stable_y
            # Hard-sync OS cursor to that position + reset EMA history.
            # This ensures mouseDown fires exactly where cursor was, no drift.
            mouse.position        = (pinch_lock_x, pinch_lock_y)
            last_x, last_y        = pinch_lock_x, pinch_lock_y
            reset_smoothing()
            pinch_start_time      = now
            interaction_state     = STATE_PINCH_STARTED
            cursor_move_enabled   = False
            cursor_valid_streak   = 0
            cursor_invalid_streak = 0
            drag_open_streak      = 0   # FIX 2: reset streak on new pinch
            print("🤏 Pinch detected — cursor locked")

        elif is_cursor_mode_gesture(fs):
            # Debounce ON: require N consecutive valid frames
            cursor_valid_streak   += 1
            cursor_invalid_streak  = 0

            if cursor_valid_streak >= CURSOR_DEBOUNCE_FRAMES:
                cursor_move_enabled = True

            if cursor_move_enabled:
                raw_x, raw_y = tip_to_screen(tip)
                sx, sy       = smooth_cursor(raw_x, raw_y)
                delta        = np.hypot(sx - last_x, sy - last_y)

                if delta > DEAD_ZONE:
                    mouse.position = (sx, sy)
                    last_x, last_y = sx, sy
                    last_stable_x  = last_x
                    last_stable_y  = last_y

                display_x, display_y = last_x, last_y

            else:
                display_x, display_y = last_stable_x, last_stable_y

        else:
            # Debounce OFF: require N consecutive invalid frames
            cursor_invalid_streak += 1
            cursor_valid_streak    = 0

            if cursor_invalid_streak >= CURSOR_DEBOUNCE_FRAMES:
                if cursor_move_enabled:
                    cursor_move_enabled = False
                    mouse.position      = (last_stable_x, last_stable_y)
                    last_x, last_y      = last_stable_x, last_stable_y
                    reset_smoothing()
                    print("🔒 Cursor locked at stable position")

            display_x, display_y = last_stable_x, last_stable_y

        draw_hud(frame, interaction_state, display_x, display_y, activation_progress)
        return

    # ── PINCH_STARTED: phase 1 — click confirmation timer ─────
    if interaction_state == STATE_PINCH_STARTED:

        display_x, display_y = pinch_lock_x, pinch_lock_y

        if pinching:
            elapsed  = now - pinch_start_time

            if elapsed < PINCH_PHASE1_SEC:
                progress = elapsed / PINCH_PHASE1_SEC
                # Show phase-1 arc on the cursor overlay (not webcam)
                set_overlay(visible=True, phase=1, progress=progress)
            else:
                interaction_state = STATE_CLICK_ARMED
                print("🎯 Click armed — release to click, hold for drag")

        else:
            # Released before phase 1 → cancel
            hide_overlay()
            interaction_state     = STATE_CURSOR_MOVE
            pinch_start_time      = None
            cursor_move_enabled   = False
            cursor_valid_streak   = 0
            cursor_invalid_streak = 0
            last_stable_x         = pinch_lock_x
            last_stable_y         = pinch_lock_y
            last_x, last_y        = pinch_lock_x, pinch_lock_y
            reset_smoothing()
            print("❌ Pinch cancelled")

        draw_hud(frame, interaction_state, display_x, display_y, activation_progress)
        return

    # ── CLICK_ARMED: phase 2 timer, release = click ───────────
    if interaction_state == STATE_CLICK_ARMED:

        display_x, display_y = pinch_lock_x, pinch_lock_y
        elapsed              = now - pinch_start_time
        phase2_elapsed       = elapsed - PINCH_PHASE1_SEC

        if pinching:
            phase2_progress = min(phase2_elapsed / PINCH_PHASE2_SEC, 1.0)

            if phase2_elapsed < PINCH_PHASE2_SEC:
                # Show full phase-1 ring + growing phase-2 arc
                set_overlay(visible=True, phase=2,
                            progress=phase2_progress, phase1_bg=True)
            else:
                # Phase 2 complete → drag active.
                # pinch_lock_x/y already synced to live tip at pinch-start (see CURSOR_MOVE).
                # Reset smoothing history now so first drag frame has no EMA lag.
                # Press immediately (no timer) — position already correct, no need to delay.
                reset_smoothing()
                interaction_state = STATE_DRAG_ACTIVE
                drag_open_streak  = 0   # FIX 2: reset streak on drag entry
                mouse.press(Button.left)
                drag_is_active = True
                print("🖱  Drag Active — mouseDown")

        else:
            # Released in click window → LEFT CLICK
            # Use press+release instead of click() — more reliable on macOS M-series
            # threading.Timer avoids blocking Tkinter main thread with time.sleep
            mouse.press(Button.left)
            threading.Timer(0.05, lambda: mouse.release(Button.left)).start()
            flash_end_time        = now + 0.25
            interaction_state     = STATE_CURSOR_MOVE
            pinch_start_time      = None
            cursor_move_enabled   = False
            cursor_valid_streak   = 0
            cursor_invalid_streak = 0
            last_stable_x         = pinch_lock_x
            last_stable_y         = pinch_lock_y
            last_x, last_y        = pinch_lock_x, pinch_lock_y
            reset_smoothing()
            print("🖱  LEFT CLICK")

        # Flash: show green completion ring on overlay
        if now < flash_end_time:
            set_overlay(visible=True, phase=1, progress=1.0, flash=True)

        draw_hud(frame, interaction_state, display_x, display_y, activation_progress)
        return

    # ── DRAG_ACTIVE: mouseDown held, cursor follows hand ──────
    if interaction_state == STATE_DRAG_ACTIVE:

        # FIX 1 + FIX 3: compute thumb-index distance directly (midpoint approach)
        # and check against the wider EXIT threshold.
        # Using raw landmark distance (not is_pinch_gesture()) because we also
        # need the individual landmarks for midpoint cursor tracking below.
        thumb     = right_lm[4]
        drag_dist = math.hypot(tip.x - thumb.x, tip.y - thumb.y)
        still_pinching = drag_dist < PINCH_THRESHOLD_EXIT   # FIX 1: EXIT threshold

        if still_pinching:
            # FIX 2: confirmed pinching this frame → reset open streak
            drag_open_streak = 0

            # FIX 3: use midpoint of thumb tip (4) + index tip (8) for cursor.
            # Index tip alone shifts down when finger curls into pinch.
            # Midpoint stays stable and tracks the hand's grip center.
            mid_tip = type('_', (), {
                'x': (tip.x + thumb.x) * 0.5,
                'y': (tip.y + thumb.y) * 0.5,
            })()
            raw_x, raw_y = tip_to_screen(mid_tip)
            # Skip EMA during drag — raw coords, no lag. Dead-zone absorbs jitter.
            delta = np.hypot(raw_x - last_x, raw_y - last_y)

            if delta > DEAD_ZONE:
                mouse.position = (raw_x, raw_y)
                last_x, last_y = raw_x, raw_y
                last_stable_x  = last_x
                last_stable_y  = last_y

            display_x, display_y = raw_x, raw_y

            # Show full phase-2 drag ring on cursor overlay
            set_overlay(visible=True, phase=2, progress=1.0)

        else:
            # FIX 2: fingers appear open, but don't release yet.
            # Increment streak and wait for N consecutive open frames.
            # This absorbs MediaPipe jitter (1–2 bad frames) without dropping drag.
            drag_open_streak += 1
            print(f"   ↳ release guard: {drag_open_streak}/{DRAG_RELEASE_FRAMES_NEEDED}")

            # Keep cursor position and overlay alive during the guard window
            display_x, display_y = last_x, last_y
            set_overlay(visible=True, phase=2, progress=1.0)

            if drag_open_streak >= DRAG_RELEASE_FRAMES_NEEDED:
                # N consecutive open frames confirmed → intentional release
                hide_overlay()
                mouse.release(Button.left)
                drag_is_active        = False
                drag_open_streak      = 0
                interaction_state     = STATE_CURSOR_MOVE
                pinch_start_time      = None
                cursor_move_enabled   = False
                cursor_valid_streak   = 0
                cursor_invalid_streak = 0
                last_stable_x         = last_x
                last_stable_y         = last_y
                reset_smoothing()
                print("🖱  mouseUp — Drag ended")

        draw_hud(frame, interaction_state, display_x, display_y, activation_progress)
        return


# ══════════════════════════════════════════════════════════════
# MAIN LOOP — runs in background thread (Tkinter owns main thread)
# ══════════════════════════════════════════════════════════════

def cv2_loop():
    global interaction_state, drag_is_active, display_x, display_y
    global activation_start_time, drag_open_streak

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Webcam read failed.")
            break

        global frame_count, last_results
        frame_count += 1
        frame = cv2.flip(frame, 1)

        # Adaptive frame skip: run MediaPipe every frame during drag
        # (coords update at full cam FPS → no stale-landmark lag during drag).
        # All other states keep every-3-frame skip to save CPU.
        dragging_now  = (interaction_state == STATE_DRAG_ACTIVE)
        skip_n        = 1 if dragging_now else MEDIAPIPE_EVERY_N_FRAMES
        run_mediapipe = (frame_count % skip_n == 0)
        if run_mediapipe:
            rgb          = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            last_results = hands.process(rgb)

        now = time.time()

        right_lm, left_lm = parse_hands(last_results)

        if last_results and last_results.multi_hand_landmarks:
            for hand_landmarks in last_results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

        if left_lm is not None:
            handle_left_hand(left_lm, frame, now)

        if right_lm is not None:
            handle_right_hand(right_lm, frame, now)

        if right_lm is None:
            reset_smoothing()
            activation_start_time = None
            if interaction_state == STATE_DRAG_ACTIVE:
                mouse.release(Button.left)
                drag_is_active    = False
                drag_open_streak  = 0
                interaction_state = STATE_CURSOR_MOVE
                hide_overlay()
                print("🖱  mouseUp — Right hand lost during drag")

        if right_lm is None and left_lm is None:
            if interaction_state not in (STATE_IDLE, STATE_SYSTEM_PAUSED):
                if drag_is_active:
                    mouse.release(Button.left)
                    drag_is_active   = False
                    drag_open_streak = 0
                hide_overlay()
                SYSTEM_Y_ANCHOR    = None
                SYSTEM_LAST_Y      = None
                system_delta_accum = 0.0
                if interaction_state not in SYSTEM_STATES:
                    interaction_state = STATE_IDLE

        if right_lm is None:
            draw_hud(frame, interaction_state, display_x, display_y)

        cv2.imshow("Gesture Control — Phase 5", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            if drag_is_active:
                mouse.release(Button.left)
            hide_overlay()
            print("👋 Exiting.")
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


# ══════════════════════════════════════════════════════════════
# RUN — plain cv2 loop on main thread, no Tkinter
# ══════════════════════════════════════════════════════════════

cv2_loop()