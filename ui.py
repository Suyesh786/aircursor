# ══════════════════════════════════════════════════════════════
# ui.py — All rendering and on-frame UI overlays
# ══════════════════════════════════════════════════════════════

import cv2
import numpy as np
import time
from collections import deque

from config import (
    PHASE1_COLOR, PHASE2_COLOR, PHASE_DONE_COLOR,
    OVERLAY_RADIUS, OVERLAY_THICK,
    DRAG_RELEASE_FRAMES_NEEDED,
    SYSTEM_BAR_X_OFFSET, SYSTEM_BAR_TOP,
    SYSTEM_BAR_BOTTOM_PAD, SYSTEM_BAR_WIDTH,
)
from detector import right_filter, left_filter


# ── Pinch progress overlay state ──────────────────────────────
overlay_state = {
    "visible":   False,
    "phase":     1,
    "progress":  0.0,
    "flash":     False,
    "phase1_bg": False,
    "tip_px":    0,
    "tip_py":    0,
}


def set_overlay(visible, phase=1, progress=0.0, flash=False, phase1_bg=False):
    overlay_state["visible"]   = visible
    overlay_state["phase"]     = phase
    overlay_state["progress"]  = progress
    overlay_state["flash"]     = flash
    overlay_state["phase1_bg"] = phase1_bg


def hide_overlay():
    overlay_state["visible"] = False


def set_overlay_tip(tip_px, tip_py):
    overlay_state["tip_px"] = tip_px
    overlay_state["tip_py"] = tip_py


def draw_pinch_overlay(frame):
    state = overlay_state
    if not state["visible"]:
        return

    cx = state["tip_px"]
    cy = state["tip_py"] - OVERLAY_RADIUS - 10

    phase     = state["phase"]
    progress  = state["progress"]
    flash     = state["flash"]
    phase1_bg = state["phase1_bg"]
    r         = OVERLAY_RADIUS

    color = PHASE1_COLOR if phase == 1 else PHASE2_COLOR
    if flash:
        color = PHASE_DONE_COLOR

    cv2.circle(frame, (cx, cy), r, (60, 60, 60), OVERLAY_THICK)

    if flash:
        cv2.circle(frame, (cx, cy), r,     color, OVERLAY_THICK + 2)
        cv2.circle(frame, (cx, cy), r + 6, color, 2)
        return

    if progress <= 0.0:
        return

    if phase1_bg:
        cv2.ellipse(frame, (cx, cy), (r, r), -90, 0, 360, PHASE1_COLOR, OVERLAY_THICK)

    sweep = int(360 * progress)
    cv2.ellipse(frame, (cx, cy), (r + 6, r + 6), -90, 0, sweep, color, 2)
    cv2.ellipse(frame, (cx, cy), (r, r), -90, 0, sweep, color, OVERLAY_THICK)

    dot_r = 4 if phase == 1 else 6
    cv2.circle(frame, (cx, cy), dot_r, color, -1)

    label = "CLICK" if phase == 1 else "DRAG"
    cv2.putText(frame, label, (cx - 18, cy + r + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def draw_system_mode_overlay(frame, mode_label, color, hand_y_norm):
    BAR_X      = frame.shape[1] - SYSTEM_BAR_X_OFFSET
    BAR_TOP    = SYSTEM_BAR_TOP
    BAR_BOTTOM = frame.shape[0] - SYSTEM_BAR_BOTTOM_PAD
    BAR_H      = BAR_BOTTOM - BAR_TOP
    BAR_W      = SYSTEM_BAR_WIDTH

    cv2.rectangle(frame, (BAR_X, BAR_TOP), (BAR_X + BAR_W, BAR_BOTTOM),
                  (60, 60, 60), -1)

    level    = 1.0 - np.clip(hand_y_norm, 0.0, 1.0)
    fill_top = int(BAR_TOP + BAR_H * (1.0 - level))
    cv2.rectangle(frame, (BAR_X, fill_top), (BAR_X + BAR_W, BAR_BOTTOM),
                  color, -1)

    marker_y = int(BAR_TOP + BAR_H * hand_y_norm)
    cv2.line(frame, (BAR_X - 6, marker_y),
             (BAR_X + BAR_W + 6, marker_y), (255, 255, 255), 2)

    cv2.putText(frame, mode_label,
                (BAR_X - 30, BAR_TOP - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)


# HUD labels keyed by interaction state string (matches gesture.py constants)
STATE_HUD = {
    "IDLE":            ("IDLE — Hold ☝️  1s (right) to activate",     (180, 180, 180)),
    "CURSOR_MOVE":     ("Cursor Mode Active",                          (0,   255, 0  )),
    "SYSTEM_PAUSED":   ("PAUSED — Thumbs-up again to resume",          (0,   165, 255)),
    "PINCH_STARTED":   ("Pinch — Hold for CLICK",                      (0,   230, 255)),
    "CLICK_ARMED":     ("Pinch — Release = CLICK | Hold = DRAG",       (80,  60,  255)),
    "DRAG_PENDING":    ("Drag Arming...",                               (80,  60,  255)),
    "DRAG_ACTIVE":     ("DRAG ACTIVE — Release to drop",               (50,  255, 120)),
    "VOLUME_MODE":     ("VOLUME — Move hand up/down",                  (255, 200, 0  )),
    "BRIGHTNESS_MODE": ("BRIGHTNESS — Move hand up/down",              (0,   200, 255)),
}


def draw_hud(frame, state, disp_x, disp_y, screen_w, screen_h,
             activation_progress=0.0, drag_open_streak=0):
    label, color = STATE_HUD.get(state, ("Unknown", (255, 255, 255)))

    cv2.putText(frame, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    cv2.putText(frame, f"Cursor: ({disp_x}, {disp_y})", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
    cv2.putText(frame, f"Screen: {screen_w}x{screen_h}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)

    if state == "DRAG_ACTIVE" and drag_open_streak > 0:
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

    right_ok = right_filter.is_active()
    left_ok  = left_filter.is_active()
    cv2.putText(frame, f"R:{('✓' if right_ok else '·')} L:{('✓' if left_ok else '·')}",
                (10, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1)


# ══════════════════════════════════════════════════════════════
# DEBUG HUD — FPS + tracking state, top-right panel
# ══════════════════════════════════════════════════════════════

# FPS rolling window (EMA smoothed)
_fps_times: deque = deque(maxlen=30)
_fps_ema: float = 0.0
_FPS_EMA_ALPHA = 0.15   # lower = smoother but slower to react

_FONT       = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.38
_FONT_THICK = 1
_LINE_H     = 16        # px per row
_PAD_X      = 7
_PAD_Y      = 6
_PANEL_W    = 148
_BG_ALPHA   = 0.55      # panel transparency

# HUD throttle — redraw every 3 frames
_hud_frame_ctr: int = 0
_hud_cache = None   # (px, py, panel_h, panel_img)


def _tracker_label(filt) -> tuple[str, tuple]:
    """Map HandTemporalFilter internal state → display label + color."""
    s = filt._state
    if s == "ACTIVE":
        return "ACTIVE",  (80, 220, 80)
    if s == "PENDING":
        return "GRACE",   (200, 200, 0)
    # ABSENT — distinguish miss_frames via lose_ctr
    if filt._lose_ctr > 0:
        return "LOST",    (60, 60, 255)
    return "IDLE",        (120, 120, 120)


def tick_fps() -> float:
    """Call once per frame. Returns current smoothed FPS."""
    global _fps_ema
    now = time.perf_counter()
    _fps_times.append(now)
    if len(_fps_times) >= 2:
        elapsed = _fps_times[-1] - _fps_times[0]
        if elapsed > 0:
            raw_fps = (len(_fps_times) - 1) / elapsed
            if _fps_ema == 0.0:
                _fps_ema = raw_fps
            else:
                _fps_ema = _FPS_EMA_ALPHA * raw_fps + (1.0 - _FPS_EMA_ALPHA) * _fps_ema
    return _fps_ema


def draw_debug_hud(frame, debug_data: dict):
    """
    Render compact debug HUD in top-right corner.
    Panel is cached and redrawn every 3 frames to reduce overhead.

    debug_data keys (all optional):
        fps          float  — smoothed FPS (from tick_fps())
        state        str    — interaction state string
        session      bool   — cursor_session_owned
        cursor_cont  bool   — cursor_move_enabled
    """
    global _hud_frame_ctr, _hud_cache

    _hud_frame_ctr += 1
    if _hud_frame_ctr % 3 == 0 or _hud_cache is None:
        fps         = debug_data.get("fps",         _fps_ema)
        state       = debug_data.get("state",       "?")
        session     = debug_data.get("session",     False)
        cursor_cont = debug_data.get("cursor_cont", False)

        r_label, r_color = _tracker_label(right_filter)
        l_label, l_color = _tracker_label(left_filter)

        rows = [
            (f"FPS: {fps:.0f}",           _fps_color(fps)),
            (f"R_TRACK: {r_label}",       r_color),
            (f"L_TRACK: {l_label}",       l_color),
            (f"CURSOR: {'LOCKED' if session else 'FREE'}",
             (80, 220, 80) if session else (140, 140, 140)),
            (f"STATE: {state}",           (200, 200, 200)),
            (f"CONT: {'ON' if cursor_cont else 'OFF'}",
             (80, 220, 80) if cursor_cont else (140, 140, 140)),
        ]

        n_rows  = len(rows)
        panel_h = _PAD_Y * 2 + n_rows * _LINE_H
        fw      = frame.shape[1]
        px      = fw - _PANEL_W - 8
        py      = 8

        # Build panel on a small scratch surface — avoids full-frame copy
        panel = np.zeros((panel_h, _PANEL_W, 3), dtype=np.uint8)
        panel[:] = (18, 18, 18)

        tx = _PAD_X
        ty = _PAD_Y + _LINE_H - 3
        for text, color in rows:
            cv2.putText(panel, text, (tx, ty),
                        _FONT, _FONT_SCALE, color, _FONT_THICK, cv2.LINE_AA)
            ty += _LINE_H

        _hud_cache = (px, py, panel_h, panel)

    if _hud_cache is None:
        return

    px, py, panel_h, panel = _hud_cache
    fw = frame.shape[1]

    # Blend cached panel onto frame
    roi = frame[py:py + panel_h, px:px + _PANEL_W]
    cv2.addWeighted(panel, _BG_ALPHA, roi, 1.0 - _BG_ALPHA, 0, roi)
    cv2.rectangle(frame, (px, py), (px + _PANEL_W, py + panel_h), (70, 70, 70), 1)


def _fps_color(fps: float) -> tuple:
    if fps >= 25:
        return (80, 220, 80)    # green — healthy
    if fps >= 15:
        return (0, 200, 255)    # yellow-ish — degraded
    return (60, 60, 255)        # red — bad