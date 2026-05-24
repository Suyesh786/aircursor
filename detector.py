# ══════════════════════════════════════════════════════════════
# detector.py — Gesture intelligence engine
# ══════════════════════════════════════════════════════════════

import math
import time
import numpy as np
import mediapipe as mp

from config import (
    DEBUG_MODE,
    HAND_MIN_SIZE, HAND_MIN_SPREAD,
    HAND_MIN_CONFIDENCE, HAND_EDGE_MARGIN,
    HAND_CONFIRM_FRAMES_NEEDED, HAND_LOSE_FRAMES_NEEDED,
    ROLE_CONFIRM_FRAMES, ROLE_LOCK_FRAMES,
    PINCH_THRESHOLD_ENTER, PINCH_THRESHOLD_EXIT,
    MIDDLE_PINCH_THRESHOLD,
    TRACKER_MAX_INSTANCES, TRACKER_MATCH_MAX_DIST,
    TRACKER_REACQUIRE_MAX_DIST, TRACKER_MEMORY_TIMEOUT_SEC,
    TRACKER_VELOCITY_BLEND, TRACKER_ROLE_INIT_FRAMES,
    MP_MAX_HANDS, MP_MODEL_COMPLEXITY,
    MP_MIN_DETECTION_CONFIDENCE, MP_MIN_TRACKING_CONFIDENCE,
    TRACKING_MIN_CONFIDENCE,
    TRACKING_MIN_SPREAD, TRACKING_MIN_SIZE,
)


def _dbg(msg: str):
    if DEBUG_MODE:
        print(msg)


# ══════════════════════════════════════════════════════════════
# MEDIAPIPE SETUP
# ══════════════════════════════════════════════════════════════

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=MP_MAX_HANDS,
    model_complexity=MP_MODEL_COMPLEXITY,
    min_detection_confidence=MP_MIN_DETECTION_CONFIDENCE,
    min_tracking_confidence=MP_MIN_TRACKING_CONFIDENCE,
)


# ══════════════════════════════════════════════════════════════
# DUAL-MODE HAND VALIDATION
#
# MODE 1 — ACQUISITION (tracking=False):
#   Basic anatomical validation. Rejects obvious non-hands.
#   Forgiving — designed to acquire fast.
#
# MODE 2 — TRACKING (tracking=True):
#   Very relaxed. Trust continuity. Tolerates motion blur,
#   foreshortening, landmark deformation.
#   Only hard off-screen rejection kept.
# ══════════════════════════════════════════════════════════════

def validate_hand(
    lm,
    confidence: float,
    tracking: bool = False,
    motion_speed: float = 0.0,   # kept for API compat, unused
) -> tuple[bool, str]:

    min_conf = TRACKING_MIN_CONFIDENCE if tracking else HAND_MIN_CONFIDENCE
    if confidence < min_conf:
        return False, f"low_confidence({confidence:.2f})"

    xs = np.array([l.x for l in lm])
    ys = np.array([l.y for l in lm])
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    # Edge rejection
    if tracking:
        if x_min < -0.05 or x_max > 1.05 or y_min < -0.05 or y_max > 1.05:
            return False, "off_screen"
    else:
        edge = HAND_EDGE_MARGIN
        if x_min < edge or x_max > 1.0 - edge or y_min < edge or y_max > 1.0 - edge:
            return False, "near_edge"

    # Size
    bb_w = x_max - x_min
    bb_h = y_max - y_min
    diag = math.hypot(bb_w, bb_h)
    min_size = TRACKING_MIN_SIZE if tracking else HAND_MIN_SIZE
    if diag < min_size:
        return False, f"too_small({diag:.3f})"

    # Spread — catches single-point / collapsed detections
    min_spread = TRACKING_MIN_SPREAD if tracking else HAND_MIN_SPREAD
    spread = math.hypot(xs.std(), ys.std())
    if spread < min_spread:
        return False, f"clustered({spread:.3f})"

    return True, "ok"


# ══════════════════════════════════════════════════════════════
# TEMPORAL VALIDATION — confirmation streaks
# ══════════════════════════════════════════════════════════════

class HandTemporalFilter:
    """
    Minimal gate. Physical slot is primary continuity.
    ABSENT → ACTIVE on first valid detection.
    ACTIVE: pass-through. Lose only when slot dark for HAND_LOSE_FRAMES_NEEDED frames.
    """

    def __init__(self, name: str):
        self.name      = name
        self._state    = "ABSENT"
        self._lose_ctr = 0
        self._last_lm  = None

    def update(self, lm, confidence: float, motion_speed: float = 0.0):
        if self._state == "ACTIVE":
            if lm is not None:
                self._lose_ctr = 0
                self._last_lm  = lm
                return lm
            self._lose_ctr += 1
            if self._lose_ctr >= HAND_LOSE_FRAMES_NEEDED:
                self._state    = "ABSENT"
                self._last_lm  = None
                self._lose_ctr = 0
                _dbg(f"❌ {self.name} hand lost")
                return None
            return self._last_lm   # grace

        # ABSENT — acquire on first valid frame
        if lm is not None:
            valid, _ = validate_hand(lm, confidence, tracking=False)
            if valid:
                self._state    = "ACTIVE"
                self._lose_ctr = 0
                self._last_lm  = lm
                _dbg(f"✅ {self.name} hand acquired")
                return lm
        return None

    def is_active(self):
        return self._state == "ACTIVE"

    def reset(self):
        self._state    = "ABSENT"
        self._lose_ctr = 0
        self._last_lm  = None


right_filter = HandTemporalFilter("RIGHT")
left_filter  = HandTemporalFilter("LEFT")


# ══════════════════════════════════════════════════════════════
# PHYSICAL HAND TRACKING — centroid identity
# ══════════════════════════════════════════════════════════════

def _hand_centroid(lm):
    xs = [l.x for l in lm]
    ys = [l.y for l in lm]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _centroid_dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class PhysicalHandSlot:
    """
    Persistent physical-hand instance.
    Role is stable — resists brief MP label flips via temporal voting.
    """

    def __init__(self, slot_id: int):
        self.slot_id          = slot_id
        self.role             = None
        self._label_history   = []
        self._opposite_ctr    = 0
        self._role_init_ctr   = 0
        self.last_centroid    = None
        self.last_velocity    = (0.0, 0.0)
        self.last_lm          = None
        self.last_confidence  = 0.0
        self.last_seen_time   = 0.0
        self.miss_frames      = 0
        self.active           = False
        self.current_speed    = 0.0

    def _majority_label(self):
        if not self._label_history:
            return None
        return "Left" if self._label_history.count("Left") > self._label_history.count("Right") else "Right"

    def _try_flip_role(self, majority: str):
        if majority == self.role:
            self._opposite_ctr = 0
            return
        self._opposite_ctr += 1
        if self._opposite_ctr >= ROLE_LOCK_FRAMES:
            old = self.role
            self.role = majority
            self._opposite_ctr = 0
            self._label_history = []
            print(f"🔄 Slot {self.slot_id} role: {old} → {self.role}")

    def observe(self, lm, raw_label: str, confidence: float, now: float):
        centroid = _hand_centroid(lm)

        if self.last_centroid is not None:
            vx = centroid[0] - self.last_centroid[0]
            vy = centroid[1] - self.last_centroid[1]
            bvx = TRACKER_VELOCITY_BLEND * vx + (1.0 - TRACKER_VELOCITY_BLEND) * self.last_velocity[0]
            bvy = TRACKER_VELOCITY_BLEND * vy + (1.0 - TRACKER_VELOCITY_BLEND) * self.last_velocity[1]
            self.last_velocity = (bvx, bvy)
            self.current_speed = math.hypot(bvx, bvy)
        else:
            self.current_speed = 0.0

        self._label_history.append(raw_label)
        if len(self._label_history) > ROLE_CONFIRM_FRAMES:
            self._label_history.pop(0)

        majority = self._majority_label()

        if self.role is None:
            self._role_init_ctr += 1
            if self._role_init_ctr >= TRACKER_ROLE_INIT_FRAMES:
                self.role = majority
                print(f"📌 Slot {self.slot_id} role: {self.role}")
        else:
            self._try_flip_role(majority)

        self.last_centroid   = centroid
        self.last_lm         = lm
        self.last_confidence = confidence
        self.last_seen_time  = now
        self.miss_frames     = 0
        self.active          = True

    def mark_missed(self, now: float):
        self.miss_frames += 1
        self.current_speed *= 0.7
        if (now - self.last_seen_time) > TRACKER_MEMORY_TIMEOUT_SEC:
            self.reset()

    def reset(self):
        self.role            = None
        self._label_history  = []
        self._opposite_ctr   = 0
        self._role_init_ctr  = 0
        self.last_centroid   = None
        self.last_velocity   = (0.0, 0.0)
        self.last_lm         = None
        self.last_confidence = 0.0
        self.miss_frames     = 0
        self.active          = False
        self.current_speed   = 0.0


class HandTrackingEngine:
    """Routes detections to persistent physical slots via nearest-centroid matching."""

    def __init__(self):
        self._slots = [PhysicalHandSlot(i) for i in range(TRACKER_MAX_INSTANCES)]

    def _assign_detections(self, detections, now: float):
        # Single-user: ≤2 detections, ≤2 slots. Greedy nearest-centroid, no sort.
        used_slot = set()

        for det in detections:
            centroid  = det["centroid"]
            best_slot = None
            best_dist = float("inf")
            for si, slot in enumerate(self._slots):
                if si in used_slot:
                    continue
                if slot.last_centroid is None:
                    if not slot.active and slot.role is None:
                        # empty slot — use if nothing better found
                        if best_slot is None:
                            best_slot = si
                            best_dist = float("inf") - 1  # prefer occupied slots first
                    continue
                dist   = _centroid_dist(centroid, slot.last_centroid)
                thresh = TRACKER_REACQUIRE_MAX_DIST if (slot.active and slot.miss_frames > 0) else TRACKER_MATCH_MAX_DIST
                if dist < thresh and dist < best_dist:
                    best_dist = dist
                    best_slot = si

            if best_slot is not None:
                used_slot.add(best_slot)
                self._slots[best_slot].observe(det["lm"], det["raw_label"], det["confidence"], now)

        for si, slot in enumerate(self._slots):
            if si not in used_slot and slot.active:
                slot.mark_missed(now)

    def process(self, results):
        now = time.time()
        detections = []

        if results and results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness,
            ):
                raw_label = handedness.classification[0].label
                conf      = handedness.classification[0].score
                lm        = hand_landmarks.landmark
                detections.append({
                    "lm":        lm,
                    "raw_label": raw_label,
                    "confidence": conf,
                    "centroid":  _hand_centroid(lm),
                })

        if detections:
            self._assign_detections(detections, now)
        else:
            for slot in self._slots:
                if slot.active:
                    slot.mark_missed(now)

        raw_right_lm, raw_right_conf, raw_right_speed = None, 0.0, 0.0
        raw_left_lm,  raw_left_conf,  raw_left_speed  = None, 0.0, 0.0

        for slot in self._slots:
            if not slot.active or slot.role is None or slot.last_lm is None:
                continue
            if slot.role == "Right":
                raw_right_lm    = slot.last_lm
                raw_right_conf  = slot.last_confidence
                raw_right_speed = slot.current_speed
            elif slot.role == "Left":
                raw_left_lm    = slot.last_lm
                raw_left_conf  = slot.last_confidence
                raw_left_speed = slot.current_speed

        return (
            raw_right_lm, raw_right_conf, raw_right_speed,
            raw_left_lm,  raw_left_conf,  raw_left_speed,
        )


_tracking_engine = HandTrackingEngine()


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

def is_cursor_mode_gesture(fs):
    return (
        fs["index"]  == True  and
        fs["middle"] == False and
        fs["ring"]   == False and
        fs["pinky"]  == False
    )


def is_index_thumb_pinch(lm, exiting=False):
    tx, ty    = lm[4].x, lm[4].y
    ix, iy    = lm[8].x, lm[8].y
    dist      = math.hypot(tx - ix, ty - iy)
    threshold = PINCH_THRESHOLD_EXIT if exiting else PINCH_THRESHOLD_ENTER
    return dist < threshold, dist


is_pinch_gesture = is_index_thumb_pinch


def is_thumbs_up(fs):
    return (
        fs["thumb"]  == True  and
        fs["index"]  == False and
        fs["middle"] == False and
        fs["ring"]   == False and
        fs["pinky"]  == False
    )


def is_left_index_thumb_pinch(lm):
    tx, ty = lm[4].x, lm[4].y
    ix, iy = lm[8].x, lm[8].y
    dist   = math.hypot(tx - ix, ty - iy)
    return dist < PINCH_THRESHOLD_ENTER, dist


def is_middle_thumb_pinch(lm):
    tx, ty = lm[4].x,  lm[4].y
    mx, my = lm[12].x, lm[12].y
    dist   = math.hypot(tx - mx, ty - my)
    return dist < MIDDLE_PINCH_THRESHOLD, dist


# ══════════════════════════════════════════════════════════════
# HAND PARSING PIPELINE
# ══════════════════════════════════════════════════════════════

def parse_hands(results):
    """
    Extract, track, validate, and temporally filter left/right landmarks.
    Returns right_lm, left_lm — validated landmarks or None.
    """
    (
        raw_right_lm, raw_right_conf, raw_right_speed,
        raw_left_lm,  raw_left_conf,  raw_left_speed,
    ) = _tracking_engine.process(results)

    right_lm = right_filter.update(raw_right_lm, raw_right_conf, motion_speed=raw_right_speed)
    left_lm  = left_filter.update(raw_left_lm,   raw_left_conf,  motion_speed=raw_left_speed)

    return right_lm, left_lm