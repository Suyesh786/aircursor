# ══════════════════════════════════════════════════════════════
# gesture.py — Main application loop (orchestration)
#   Imports config + detector + ui; orchestrates app.
# ══════════════════════════════════════════════════════════════

import cv2
import pyautogui
import numpy as np
import time
import math
import subprocess
import threading
from pynput.mouse import Controller as MouseController, Button

from config import (
    CAM_INDEX, CAM_WIDTH, CAM_HEIGHT,
    ONE_EURO_FREQ, ONE_EURO_MINCUTOFF, ONE_EURO_BETA, ONE_EURO_DCUTOFF,
    DEAD_ZONE,
    FRAME_MARGIN_X, FRAME_MARGIN_Y,
    PINCH_PHASE1_SEC, PINCH_PHASE2_SEC,
    PINCH_THRESHOLD_ENTER, PINCH_THRESHOLD_EXIT,
    DRAG_RELEASE_FRAMES_NEEDED,
    CURSOR_DEBOUNCE_FRAMES,
    CURSOR_TRACK_LOSS_TIMEOUT, CURSOR_SESSION_GRACE_FRAMES,
    RIGHT_HAND_ABSENT_GRACE_FRAMES, RIGHT_HAND_ABSENT_TIMEOUT_SEC,
    SMOOTHING_RESET_DELAY_FRAMES,
    CURSOR_PREDICT_MAX_FRAMES, CURSOR_PREDICT_DECAY,
    ACTIVATION_HOLD_SEC,
    SYSTEM_Y_THRESHOLD, SYSTEM_EVENT_COOLDOWN,
    MEDIAPIPE_EVERY_N_FRAMES,
    HAND_CONFIRM_FRAMES_NEEDED, HAND_LOSE_FRAMES_NEEDED, ROLE_LOCK_FRAMES,
    DEBUG_MODE,
)

from detector import (
    hands, mp_hands, mp_drawing, mp_styles,
    validate_hand,
    parse_hands,
    get_finger_states,
    is_cursor_mode_gesture,
    is_pinch_gesture,
    is_thumbs_up,
    is_left_index_thumb_pinch,
    is_middle_thumb_pinch,
)

from ui import (
    draw_pinch_overlay,
    draw_system_mode_overlay,
    draw_hud,
    draw_debug_hud,
    tick_fps,
    set_overlay,
    hide_overlay,
    set_overlay_tip,
)

# ══════════════════════════════════════════════════════════════
# DEBUG LOGGING HELPER
# ══════════════════════════════════════════════════════════════

def _dbg(msg):
    """Print only when DEBUG_MODE is enabled — suppresses realtime spam."""
    if DEBUG_MODE:
        print(msg)


# ══════════════════════════════════════════════════════════════
# SAFETY + SCREEN SETUP
# ══════════════════════════════════════════════════════════════

mouse = MouseController()

try:
    _test_pos = mouse.position
    print(f"✅ Mouse control OK (pos: {_test_pos})")
except Exception as e:
    print(f"⚠️  Mouse access error: {e}")
    print("   → macOS: grant Accessibility permission to Terminal in System Settings")

SCREEN_W, SCREEN_H = pyautogui.size()
print(f"🖥  Screen resolution: {SCREEN_W} x {SCREEN_H}")

# ══════════════════════════════════════════════════════════════
# SMOOTHING — One-Euro Filter
# ══════════════════════════════════════════════════════════════

smoothing_reset_pending = 0


class _OneEuroFilter:
    """One-Euro Filter for a single axis.

    Adapts cutoff frequency to signal speed:
    - slow movement  → low cutoff  → heavy smoothing, no jitter
    - fast movement  → high cutoff → low latency, direct tracking
    """

    def __init__(self, freq, mincutoff, beta, dcutoff):
        self._freq      = freq
        self._mincutoff = mincutoff
        self._beta      = beta
        self._dcutoff   = dcutoff
        self._x         = None   # filtered value
        self._dx        = 0.0    # filtered derivative
        self._last_time = None

    def _alpha(self, cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, value, timestamp):
        if self._last_time is None or self._x is None:
            self._x         = value
            self._dx        = 0.0
            self._last_time = timestamp
            return value

        dt = timestamp - self._last_time
        if dt <= 0.0:
            dt = 1.0 / self._freq   # guard against zero/negative dt
        self._last_time = timestamp

        # Derivative (speed estimate), low-pass filtered
        dx_raw       = (value - self._x) / dt
        alpha_d      = self._alpha(self._dcutoff, dt)
        self._dx     = alpha_d * dx_raw + (1.0 - alpha_d) * self._dx

        # Adaptive cutoff: higher speed → higher cutoff → less smoothing
        cutoff       = self._mincutoff + self._beta * abs(self._dx)
        alpha        = self._alpha(cutoff, dt)
        self._x      = alpha * value + (1.0 - alpha) * self._x
        return self._x

    def reset(self):
        self._x         = None
        self._dx        = 0.0
        self._last_time = None


class _OneEuroCursor:
    """Two-axis One-Euro Filter for cursor smoothing."""

    def __init__(self):
        self._fx = _OneEuroFilter(ONE_EURO_FREQ, ONE_EURO_MINCUTOFF,
                                  ONE_EURO_BETA, ONE_EURO_DCUTOFF)
        self._fy = _OneEuroFilter(ONE_EURO_FREQ, ONE_EURO_MINCUTOFF,
                                  ONE_EURO_BETA, ONE_EURO_DCUTOFF)
        self.initialized = False

    def filter(self, raw_x, raw_y, timestamp):
        self.initialized = True
        fx = self._fx.filter(float(raw_x), timestamp)
        fy = self._fy.filter(float(raw_y), timestamp)
        return int(fx), int(fy)

    def reset(self):
        self._fx.reset()
        self._fy.reset()
        self.initialized = False


# Shared filter instances — one for normal cursor, one for drag
_cursor_filter = _OneEuroCursor()
_drag_filter   = _OneEuroCursor()


def smooth_cursor(raw_x, raw_y):
    return _cursor_filter.filter(raw_x, raw_y, time.time())


def smooth_drag(raw_x, raw_y):
    return _drag_filter.filter(raw_x, raw_y, time.time())


def reset_smoothing():
    global smoothing_reset_pending
    _cursor_filter.reset()
    _drag_filter.reset()
    smoothing_reset_pending = 0


def schedule_smoothing_reset():
    """Defer filter reset so brief tracking loss does not jerk the cursor."""
    global smoothing_reset_pending
    smoothing_reset_pending = SMOOTHING_RESET_DELAY_FRAMES


def tick_smoothing_reset():
    """Apply deferred filter reset when grace has fully expired."""
    global smoothing_reset_pending
    if smoothing_reset_pending <= 0:
        return
    smoothing_reset_pending -= 1
    if smoothing_reset_pending == 0:
        _cursor_filter.reset()
        _drag_filter.reset()


# ══════════════════════════════════════════════════════════════
# SENSITIVITY MAPPING
# ══════════════════════════════════════════════════════════════

def tip_to_screen(tip):
    nx = (tip.x - FRAME_MARGIN_X) / (1 - 2 * FRAME_MARGIN_X)
    ny = (tip.y - FRAME_MARGIN_Y) / (1 - 2 * FRAME_MARGIN_Y)
    nx = max(0.0, min(1.0, nx))
    ny = max(0.0, min(1.0, ny))
    return int(nx * SCREEN_W), int(ny * SCREEN_H)


# ══════════════════════════════════════════════════════════════
# INTERACTION STATE MACHINE
# ══════════════════════════════════════════════════════════════

STATE_IDLE            = "IDLE"
STATE_CURSOR_MOVE     = "CURSOR_MOVE"
STATE_PINCH_STARTED   = "PINCH_STARTED"
STATE_CLICK_ARMED     = "CLICK_ARMED"
STATE_DRAG_PENDING    = "DRAG_PENDING"
STATE_DRAG_ACTIVE     = "DRAG_ACTIVE"
STATE_VOLUME_MODE     = "VOLUME_MODE"
STATE_BRIGHTNESS_MODE = "BRIGHTNESS_MODE"
STATE_SYSTEM_PAUSED   = "SYSTEM_PAUSED"

STATE_CURSOR_ACTIVE = STATE_CURSOR_MOVE
STATE_CURSOR_FROZEN = STATE_SYSTEM_PAUSED

interaction_state = STATE_IDLE

NAV_STATES = {
    STATE_CURSOR_MOVE,
    STATE_PINCH_STARTED,
    STATE_CLICK_ARMED,
    STATE_DRAG_PENDING,
    STATE_DRAG_ACTIVE,
}

SYSTEM_STATES = {
    STATE_VOLUME_MODE,
    STATE_BRIGHTNESS_MODE,
    STATE_SYSTEM_PAUSED,
}


def system_locked():
    return interaction_state in SYSTEM_STATES


def nav_locked():
    return interaction_state in NAV_STATES


# ══════════════════════════════════════════════════════════════
# WEBCAM SETUP
# ══════════════════════════════════════════════════════════════

cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

# Minimise internal buffer to reduce latency at higher resolution.
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("❌ Cannot open webcam.")
    exit()

CAM_W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
CAM_H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"📷  Webcam: {CAM_W} x {CAM_H}")
print(f"\n🖐  Gesture Control — Phase 6 (Two-Hand Interaction)")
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
print(f"  VALIDATION ACTIVE:")
print(f"   Dual-mode filter — acquisition + tracking")
print(f"   Temporal gate: {HAND_CONFIRM_FRAMES_NEEDED} confirm / {HAND_LOSE_FRAMES_NEEDED} lose frames")
print(f"   Handedness lock: {ROLE_LOCK_FRAMES} frames to flip role")
print(f"")
print(f"  DRAG FIXES ACTIVE:")
print(f"   Fix 1 — Hysteresis: enter={PINCH_THRESHOLD_ENTER}, exit={PINCH_THRESHOLD_EXIT}")
print(f"   Fix 2 — Release guard: {DRAG_RELEASE_FRAMES_NEEDED} consecutive open frames to drop")
print(f"   Fix 3 — Midpoint tracking: thumb+index midpoint used during drag")
print(f"")
print(f"  DEBUG MODE: {'ON' if DEBUG_MODE else 'OFF'}")
print(f"")
print(f"   Press Q to quit.\n")

# ══════════════════════════════════════════════════════════════
# RIGHT-HAND NAVIGATION STATE
# ══════════════════════════════════════════════════════════════

activation_start_time = None

pinch_start_time  = None
pinch_lock_x      = 0
pinch_lock_y      = 0
drag_is_active    = False
flash_end_time    = 0.0

cursor_valid_streak   = 0
cursor_invalid_streak = 0
cursor_move_enabled   = False

last_x, last_y       = SCREEN_W // 2, SCREEN_H // 2
last_stable_x        = SCREEN_W // 2
last_stable_y        = SCREEN_H // 2
display_x, display_y = SCREEN_W // 2, SCREEN_H // 2

drag_open_streak = 0

cursor_session_owned     = False
cursor_grace_frame_count = 0
cursor_loss_start_time   = None

# Right-hand tracking loss persistence
right_absent_frames      = 0
right_absent_start_time  = None
cursor_velocity_x        = 0.0
cursor_velocity_y        = 0.0
cursor_predict_frames    = 0
last_tip_norm_x          = None
last_tip_norm_y          = None

# ══════════════════════════════════════════════════════════════
# LEFT-HAND SYSTEM CONTROL STATE
# ══════════════════════════════════════════════════════════════

SYSTEM_Y_ANCHOR    = None
SYSTEM_LAST_Y      = None
system_delta_accum = 0.0
last_system_event_time = 0.0

# ══════════════════════════════════════════════════════════════
# FRAME SKIP STATE
# ══════════════════════════════════════════════════════════════

frame_count  = 0
last_results = None
current_fps  = 0.0

# ══════════════════════════════════════════════════════════════
# SYSTEM CONTROL FUNCTIONS
# ══════════════════════════════════════════════════════════════

def set_volume_delta(delta_steps):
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
# CURSOR CONTINUITY — velocity memory + short predictive step
# ══════════════════════════════════════════════════════════════

def _update_cursor_velocity(tip):
    global cursor_velocity_x, cursor_velocity_y, last_tip_norm_x, last_tip_norm_y
    if last_tip_norm_x is not None:
        # Slightly more weight on recent velocity for snappier motion tracking.
        cursor_velocity_x = 0.45 * (tip.x - last_tip_norm_x) + 0.55 * cursor_velocity_x
        cursor_velocity_y = 0.45 * (tip.y - last_tip_norm_y) + 0.55 * cursor_velocity_y
    last_tip_norm_x = tip.x
    last_tip_norm_y = tip.y


def _predict_screen_position():
    """Tiny extrapolation during brief right-hand loss."""
    global cursor_predict_frames
    if (last_tip_norm_x is None or cursor_predict_frames >= CURSOR_PREDICT_MAX_FRAMES):
        return last_stable_x, last_stable_y

    decay = CURSOR_PREDICT_DECAY ** (cursor_predict_frames + 1)
    px = max(0.0, min(1.0, last_tip_norm_x + cursor_velocity_x * decay))
    py = max(0.0, min(1.0, last_tip_norm_y + cursor_velocity_y * decay))

    class _Tip:
        pass
    t = _Tip()
    t.x, t.y = px, py
    cursor_predict_frames += 1
    return tip_to_screen(t)


def _reset_right_hand_persistence():
    global right_absent_frames, right_absent_start_time
    global cursor_predict_frames, last_tip_norm_x, last_tip_norm_y
    global cursor_velocity_x, cursor_velocity_y
    right_absent_frames     = 0
    right_absent_start_time = None
    cursor_predict_frames   = 0
    last_tip_norm_x         = None
    last_tip_norm_y         = None
    cursor_velocity_x       = 0.0
    cursor_velocity_y       = 0.0


def _right_hand_absent_should_end_session(now):
    """Only tear down nav session after prolonged right-hand disappearance."""
    global right_absent_frames, right_absent_start_time

    right_absent_frames += 1
    if right_absent_start_time is None:
        right_absent_start_time = now

    frame_ok = right_absent_frames <= RIGHT_HAND_ABSENT_GRACE_FRAMES
    time_ok  = (now - right_absent_start_time) < RIGHT_HAND_ABSENT_TIMEOUT_SEC
    return not (frame_ok and time_ok)


def _on_right_hand_seen():
    global right_absent_frames, right_absent_start_time, cursor_predict_frames
    global smoothing_reset_pending
    right_absent_frames     = 0
    right_absent_start_time = None
    cursor_predict_frames   = 0
    smoothing_reset_pending = 0


# ══════════════════════════════════════════════════════════════
# LEFT-HAND SYSTEM CONTROL LOGIC
# ══════════════════════════════════════════════════════════════

def handle_left_hand(left_lm, frame, now):
    global interaction_state
    global SYSTEM_Y_ANCHOR, SYSTEM_LAST_Y, system_delta_accum
    global last_system_event_time

    if interaction_state == STATE_SYSTEM_PAUSED:
        fs = get_finger_states(left_lm)
        if not is_thumbs_up(fs):
            interaction_state = STATE_IDLE
            _dbg("▶  System resumed")
        return True

    if interaction_state == STATE_VOLUME_MODE:
        pinching_vol, _ = is_left_index_thumb_pinch(left_lm)
        if not pinching_vol:
            interaction_state  = STATE_IDLE
            SYSTEM_Y_ANCHOR    = None
            SYSTEM_LAST_Y      = None
            system_delta_accum = 0.0
            _dbg("🔊 Volume mode exit")
        else:
            _process_system_slider(left_lm, frame, now,
                                   mode="volume",
                                   color=(255, 200, 0))
        return True

    if interaction_state == STATE_BRIGHTNESS_MODE:
        pinching_bri, _ = is_middle_thumb_pinch(left_lm)
        if not pinching_bri:
            interaction_state  = STATE_IDLE
            SYSTEM_Y_ANCHOR    = None
            SYSTEM_LAST_Y      = None
            system_delta_accum = 0.0
            _dbg("☀️  Brightness mode exit")
        else:
            _process_system_slider(left_lm, frame, now,
                                   mode="brightness",
                                   color=(0, 200, 255))
        return True

    if nav_locked():
        return False

    fs = get_finger_states(left_lm)

    if is_thumbs_up(fs):
        interaction_state = STATE_SYSTEM_PAUSED
        _dbg("⏸  System Paused")
        return True

    pinching_vol, _ = is_left_index_thumb_pinch(left_lm)
    if pinching_vol:
        interaction_state  = STATE_VOLUME_MODE
        SYSTEM_Y_ANCHOR    = left_lm[8].y
        SYSTEM_LAST_Y      = SYSTEM_Y_ANCHOR
        system_delta_accum = 0.0
        _dbg("🔊 Volume mode enter")
        return True

    pinching_bri, _ = is_middle_thumb_pinch(left_lm)
    if pinching_bri:
        interaction_state  = STATE_BRIGHTNESS_MODE
        SYSTEM_Y_ANCHOR    = left_lm[12].y
        SYSTEM_LAST_Y      = SYSTEM_Y_ANCHOR
        system_delta_accum = 0.0
        _dbg("☀️  Brightness mode enter")
        return True

    return False


def _process_system_slider(left_lm, frame, now, mode, color):
    global SYSTEM_LAST_Y, system_delta_accum, last_system_event_time

    ref_y = left_lm[8].y if mode == "volume" else left_lm[12].y

    if SYSTEM_LAST_Y is None:
        SYSTEM_LAST_Y = ref_y
        return

    raw_delta     = SYSTEM_LAST_Y - ref_y
    SYSTEM_LAST_Y = ref_y

    system_delta_accum += raw_delta

    draw_system_mode_overlay(frame, mode.upper(), color, ref_y)

    if (abs(system_delta_accum) >= SYSTEM_Y_THRESHOLD and
            now - last_system_event_time >= SYSTEM_EVENT_COOLDOWN):

        steps = int(system_delta_accum / SYSTEM_Y_THRESHOLD)
        if steps != 0:
            if mode == "volume":
                set_volume_delta(steps)
                arrow = "🔊 ▲" if steps > 0 else "🔊 ▼"
                _dbg(f"{arrow} Volume step: {steps:+d}")
            else:
                set_brightness_delta(steps)
                arrow = "☀️  ▲" if steps > 0 else "☀️  ▼"
                _dbg(f"{arrow} Brightness step: {steps:+d}")

            last_system_event_time = now
            system_delta_accum     = 0.0


# ══════════════════════════════════════════════════════════════
# CURSOR SESSION HELPERS
# ══════════════════════════════════════════════════════════════

def _acquire_cursor_session():
    global cursor_session_owned, cursor_grace_frame_count, cursor_loss_start_time
    cursor_session_owned     = True
    cursor_grace_frame_count = 0
    cursor_loss_start_time   = None
    _dbg("🔐 Cursor session acquired")


def _release_cursor_session(reason=""):
    global cursor_session_owned, cursor_grace_frame_count, cursor_loss_start_time
    global cursor_move_enabled, cursor_valid_streak, cursor_invalid_streak
    cursor_session_owned     = False
    cursor_grace_frame_count = 0
    cursor_loss_start_time   = None
    cursor_move_enabled      = False
    cursor_valid_streak      = 0
    cursor_invalid_streak    = 0
    if reason:
        _dbg(f"🔓 Cursor session released: {reason}")


def _cursor_session_should_survive(fs, now):
    global cursor_grace_frame_count, cursor_loss_start_time

    if is_thumbs_up(fs):
        return False

    if cursor_loss_start_time is None:
        cursor_loss_start_time = now

    cursor_grace_frame_count += 1

    time_ok  = (now - cursor_loss_start_time) < CURSOR_TRACK_LOSS_TIMEOUT
    frame_ok = cursor_grace_frame_count <= CURSOR_SESSION_GRACE_FRAMES

    return time_ok and frame_ok


def _reset_cursor_grace():
    global cursor_grace_frame_count, cursor_loss_start_time
    cursor_grace_frame_count = 0
    cursor_loss_start_time   = None


# ══════════════════════════════════════════════════════════════
# RIGHT-HAND NAVIGATION LOGIC
# ══════════════════════════════════════════════════════════════

def handle_right_hand(right_lm, frame, now):
    global interaction_state
    global activation_start_time
    global pinch_start_time, pinch_lock_x, pinch_lock_y
    global drag_is_active, flash_end_time
    global cursor_valid_streak, cursor_invalid_streak, cursor_move_enabled
    global last_x, last_y, last_stable_x, last_stable_y
    global display_x, display_y
    global drag_open_streak
    global cursor_session_owned

    _on_right_hand_seen()

    if interaction_state == STATE_SYSTEM_PAUSED:
        display_x, display_y = last_stable_x, last_stable_y
        hide_overlay()
        return

    if system_locked():
        display_x, display_y = last_stable_x, last_stable_y
        hide_overlay()
        return

    fs     = get_finger_states(right_lm)
    tip    = right_lm[8]
    tip_px = int(tip.x * CAM_W)
    tip_py = int(tip.y * CAM_H)
    cv2.circle(frame, (tip_px, tip_py), 12, (0, 255, 255), -1)

    set_overlay_tip(tip_px, tip_py)
    _update_cursor_velocity(tip)

    pinching, pinch_dist = is_pinch_gesture(right_lm, exiting=False)
    activation_progress  = 0.0

    if interaction_state == STATE_IDLE:

        hide_overlay()

        if is_cursor_mode_gesture(fs):
            if activation_start_time is None:
                activation_start_time = now

            elapsed             = now - activation_start_time
            activation_progress = min(elapsed / ACTIVATION_HOLD_SEC, 1.0)

            if elapsed >= ACTIVATION_HOLD_SEC:
                interaction_state     = STATE_CURSOR_MOVE
                activation_start_time = None
                cursor_valid_streak   = 0
                cursor_invalid_streak = 0
                last_stable_x         = last_x
                last_stable_y         = last_y
                reset_smoothing()
                _acquire_cursor_session()
                cursor_move_enabled = True
                _dbg("✅ Cursor Mode Active")
        else:
            activation_start_time = None

        draw_hud(frame, interaction_state, display_x, display_y,
                 SCREEN_W, SCREEN_H, activation_progress, drag_open_streak)
        return

    if interaction_state == STATE_CURSOR_MOVE:

        hide_overlay()

        if pinching:
            _reset_cursor_grace()
            pinch_lock_x          = last_stable_x
            pinch_lock_y          = last_stable_y
            mouse.position        = (pinch_lock_x, pinch_lock_y)
            last_x, last_y        = pinch_lock_x, pinch_lock_y
            reset_smoothing()
            pinch_start_time      = now
            interaction_state     = STATE_PINCH_STARTED
            cursor_valid_streak   = 0
            cursor_invalid_streak = 0
            drag_open_streak      = 0
            _dbg("🤏 Pinch detected — cursor locked")

        elif is_cursor_mode_gesture(fs):
            _reset_cursor_grace()
            cursor_valid_streak   += 1
            cursor_invalid_streak  = 0

            # During owned session, resume movement immediately without
            # waiting for full debounce — continuity trumps re-confirmation.
            if cursor_session_owned or cursor_valid_streak >= CURSOR_DEBOUNCE_FRAMES:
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
            cursor_valid_streak   = 0
            cursor_invalid_streak += 1

            if cursor_session_owned:
                # Tracking continuity:  during rapid/aggressive motion, wrist
                # rotation and motion blur frequently flicker the gesture invalid
                # for many consecutive frames — this is NORMAL, not a reason to
                # drop the session.
                #
                _brief_flicker = cursor_invalid_streak <= 18
                _moving = math.hypot(last_x - last_stable_x, last_y - last_stable_y) > DEAD_ZONE

                # Additionally check if we have recent velocity (aggressive motion)
                # — if the hand is still moving fast, it's almost certainly a
                # tracker flicker, not a genuine gesture loss.
                _has_velocity = (
                    math.hypot(cursor_velocity_x, cursor_velocity_y) > 0.003
                )

                if _cursor_session_should_survive(fs, now) or _brief_flicker or _moving or _has_velocity:
                    display_x, display_y = last_stable_x, last_stable_y
                    # Keep cursor_move_enabled so tracking resumes instantly
                    # once the gesture becomes valid again.
                    _dbg(f"   ↳ continuity hold: flicker={cursor_invalid_streak} vel={_has_velocity}")
                else:
                    _release_cursor_session("grace exhausted")
                    interaction_state = STATE_IDLE
                    mouse.position    = (last_stable_x, last_stable_y)
                    last_x, last_y    = last_stable_x, last_stable_y
                    schedule_smoothing_reset()
                    activation_start_time = None
                    _dbg("🔒 Cursor mode ended — gesture lost")
            else:
                if cursor_invalid_streak >= CURSOR_DEBOUNCE_FRAMES:
                    if cursor_move_enabled:
                        cursor_move_enabled = False
                        mouse.position      = (last_stable_x, last_stable_y)
                        last_x, last_y      = last_stable_x, last_stable_y
                        schedule_smoothing_reset()
                        _dbg("🔒 Cursor locked at stable position")

            display_x, display_y = last_stable_x, last_stable_y

        draw_hud(frame, interaction_state, display_x, display_y,
                 SCREEN_W, SCREEN_H, activation_progress, drag_open_streak)
        return

    if interaction_state == STATE_PINCH_STARTED:

        display_x, display_y = pinch_lock_x, pinch_lock_y

        if pinching:
            elapsed = now - pinch_start_time

            if elapsed < PINCH_PHASE1_SEC:
                progress = elapsed / PINCH_PHASE1_SEC
                set_overlay(visible=True, phase=1, progress=progress)
            else:
                interaction_state = STATE_CLICK_ARMED
                _dbg("🎯 Click armed — release to click, hold for drag")

        else:
            hide_overlay()
            interaction_state     = STATE_CURSOR_MOVE
            pinch_start_time      = None
            cursor_valid_streak   = 0
            cursor_invalid_streak = 0
            _reset_cursor_grace()
            last_stable_x         = pinch_lock_x
            last_stable_y         = pinch_lock_y
            last_x, last_y        = pinch_lock_x, pinch_lock_y
            reset_smoothing()
            _dbg("❌ Pinch cancelled")

        draw_hud(frame, interaction_state, display_x, display_y,
                 SCREEN_W, SCREEN_H, activation_progress, drag_open_streak)
        return

    if interaction_state == STATE_CLICK_ARMED:

        display_x, display_y = pinch_lock_x, pinch_lock_y
        elapsed              = now - pinch_start_time
        phase2_elapsed       = elapsed - PINCH_PHASE1_SEC

        if pinching:
            phase2_progress = min(phase2_elapsed / PINCH_PHASE2_SEC, 1.0)

            if phase2_elapsed < PINCH_PHASE2_SEC:
                set_overlay(visible=True, phase=2,
                            progress=phase2_progress, phase1_bg=True)
            else:
                reset_smoothing()
                interaction_state = STATE_DRAG_ACTIVE
                drag_open_streak  = 0
                mouse.press(Button.left)
                drag_is_active = True
                _dbg("🖱  Drag Active — mouseDown")

        else:
            mouse.press(Button.left)
            threading.Timer(0.05, lambda: mouse.release(Button.left)).start()
            flash_end_time        = now + 0.25
            interaction_state     = STATE_CURSOR_MOVE
            pinch_start_time      = None
            cursor_valid_streak   = 0
            cursor_invalid_streak = 0
            _reset_cursor_grace()
            last_stable_x         = pinch_lock_x
            last_stable_y         = pinch_lock_y
            last_x, last_y        = pinch_lock_x, pinch_lock_y
            reset_smoothing()
            _dbg("🖱  LEFT CLICK")

        if now < flash_end_time:
            set_overlay(visible=True, phase=1, progress=1.0, flash=True)

        draw_hud(frame, interaction_state, display_x, display_y,
                 SCREEN_W, SCREEN_H, activation_progress, drag_open_streak)
        return

    if interaction_state == STATE_DRAG_ACTIVE:

        thumb     = right_lm[4]
        drag_dist = math.hypot(tip.x - thumb.x, tip.y - thumb.y)
        still_pinching = drag_dist < PINCH_THRESHOLD_EXIT

        if still_pinching:
            drag_open_streak = 0

            mid_tip = type('_', (), {
                'x': (tip.x + thumb.x) * 0.5,
                'y': (tip.y + thumb.y) * 0.5,
            })()
            raw_x, raw_y = tip_to_screen(mid_tip)
            sx, sy = smooth_drag(raw_x, raw_y)

            delta = np.hypot(sx - last_x, sy - last_y)

            if delta > DEAD_ZONE:
                mouse.position = (sx, sy)
                last_x, last_y = sx, sy
                last_stable_x  = last_x
                last_stable_y  = last_y

            display_x, display_y = sx, sy
            set_overlay(visible=True, phase=2, progress=1.0)

        else:
            drag_open_streak += 1
            _dbg(f"   ↳ release guard: {drag_open_streak}/{DRAG_RELEASE_FRAMES_NEEDED}")

            display_x, display_y = last_x, last_y
            set_overlay(visible=True, phase=2, progress=1.0)

            if drag_open_streak >= DRAG_RELEASE_FRAMES_NEEDED:
                hide_overlay()
                mouse.release(Button.left)
                drag_is_active        = False
                drag_open_streak      = 0
                interaction_state     = STATE_CURSOR_MOVE
                pinch_start_time      = None
                cursor_valid_streak   = 0
                cursor_invalid_streak = 0
                _reset_cursor_grace()
                last_stable_x         = last_x
                last_stable_y         = last_y
                reset_smoothing()
                _dbg("🖱  mouseUp — Drag ended")

        draw_hud(frame, interaction_state, display_x, display_y,
                 SCREEN_W, SCREEN_H, activation_progress, drag_open_streak)
        return


def _handle_right_hand_absent(now):
    """
    Graceful degradation when right_lm is None.
    Avoids immediate smoothing reset and session teardown.
    """
    global interaction_state, drag_is_active, drag_open_streak
    global activation_start_time, display_x, display_y
    global cursor_session_owned

    tick_smoothing_reset()

    in_nav = interaction_state in NAV_STATES
    prolonged = _right_hand_absent_should_end_session(now)

    if interaction_state == STATE_DRAG_ACTIVE and prolonged:
        mouse.release(Button.left)
        drag_is_active    = False
        drag_open_streak  = 0
        interaction_state = STATE_CURSOR_MOVE
        hide_overlay()
        _dbg("🖱  mouseUp — Right hand lost during drag (grace expired)")

    if in_nav and cursor_session_owned:
        if prolonged:
            _release_cursor_session("right hand lost (timeout)")
            if interaction_state not in (STATE_DRAG_ACTIVE,):
                interaction_state = STATE_IDLE
            schedule_smoothing_reset()
            _reset_right_hand_persistence()
            activation_start_time = None
        else:
            px, py = _predict_screen_position()
            display_x, display_y = px, py
            if cursor_move_enabled and interaction_state == STATE_CURSOR_MOVE:
                delta = np.hypot(px - last_x, py - last_y)
                if 0 < delta <= DEAD_ZONE * 2:
                    mouse.position = (px, py)
                    last_x, last_y = px, py
    elif not in_nav and prolonged:
        if activation_start_time is not None:
            activation_start_time = None
        schedule_smoothing_reset()
        _reset_right_hand_persistence()


# ══════════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════════

def cv2_loop():
    global interaction_state, drag_is_active, display_x, display_y
    global activation_start_time, drag_open_streak
    global frame_count, last_results, current_fps
    global SYSTEM_Y_ANCHOR, SYSTEM_LAST_Y, system_delta_accum
    global cursor_session_owned

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Webcam read failed.")
            break

        frame_count += 1
        current_fps  = tick_fps()
        frame = cv2.flip(frame, 1)

        # Dynamic frame policy: process every frame during active interaction.
        # At 960x540, full-rate MediaPipe is heavier — the policy already guards
        # this by running every N frames when idle; no additional change needed.
        _active_interaction = interaction_state in NAV_STATES
        if _active_interaction or cursor_session_owned:
            run_mediapipe = True   # always process during cursor/drag/pinch
        else:
            run_mediapipe = (frame_count % MEDIAPIPE_EVERY_N_FRAMES == 0)

        if run_mediapipe:
            rgb          = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            last_results = hands.process(rgb)

        now = time.time()

        right_lm, left_lm = parse_hands(last_results)

        if last_results and last_results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(
                last_results.multi_hand_landmarks,
                last_results.multi_handedness
            ):
                lm   = hand_landmarks.landmark
                conf = handedness.classification[0].score
                ok, _ = validate_hand(lm, conf, tracking=cursor_session_owned)
                if ok:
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
        else:
            _handle_right_hand_absent(now)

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
            draw_hud(frame, interaction_state, display_x, display_y,
                     SCREEN_W, SCREEN_H, 0.0, drag_open_streak)

        draw_pinch_overlay(frame)

        if DEBUG_MODE:
            draw_debug_hud(frame, {
                "fps":         current_fps,
                "state":       interaction_state,
                "session":     cursor_session_owned,
                "cursor_cont": cursor_move_enabled,
            })

        cv2.imshow("Gesture Control — Phase 6", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            if drag_is_active:
                mouse.release(Button.left)
            hide_overlay()
            print("👋 Exiting.")
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


cv2_loop()