# ══════════════════════════════════════════════════════════════
# detector.py — Gesture intelligence engine
#   - Hand validation (triple-mode: strict acquisition / relaxed tracking /
#                       motion-aware ultra-relaxed during fast movement)
#   - Temporal filtering (confirmation streaks)
#   - Physical hand tracking (centroid identity, not MP labels)
#   - Finger state detection
#   - Gesture recognizers
#   - Hand parsing pipeline
# ══════════════════════════════════════════════════════════════

import math
import time
import numpy as np
import mediapipe as mp

from config import (
    DEBUG_MODE,
    HAND_MIN_SIZE, HAND_MIN_SPREAD, HAND_MAX_ASPECT_RATIO,
    HAND_MAX_PALM_SPAN, HAND_MIN_PALM_SPAN, HAND_MIN_CONFIDENCE,
    HAND_EDGE_MARGIN, FINGER_LEN_MIN_RATIO, FINGER_LEN_MAX_RATIO,
    FINGER_MCP_TIP,
    HAND_CONFIRM_FRAMES_NEEDED, HAND_LOSE_FRAMES_NEEDED,
    ROLE_CONFIRM_FRAMES, ROLE_LOCK_FRAMES,
    PINCH_THRESHOLD_ENTER, PINCH_THRESHOLD_EXIT,
    MIDDLE_PINCH_THRESHOLD,
    TRACKER_MAX_INSTANCES, TRACKER_MATCH_MAX_DIST,
    TRACKER_REACQUIRE_MAX_DIST, TRACKER_MEMORY_TIMEOUT_SEC,
    TRACKER_CENTROID_JUMP_MAX, TRACKER_VELOCITY_BLEND,
    TRACKER_ROLE_INIT_FRAMES,
    MP_MAX_HANDS, MP_MODEL_COMPLEXITY,
    MP_MIN_DETECTION_CONFIDENCE, MP_MIN_TRACKING_CONFIDENCE,
    TRACKING_MIN_CONFIDENCE, TRACKING_EDGE_MARGIN,
    TRACKING_MAX_ASPECT_RATIO, TRACKING_MIN_PALM_SPAN,
    TRACKING_MAX_PALM_SPAN, TRACKING_FINGER_LEN_MIN,
    TRACKING_FINGER_LEN_MAX, TRACKING_MIN_SPREAD, TRACKING_MIN_SIZE,
    MOTION_SPEED_THRESHOLD, MOTION_MIN_CONFIDENCE,
    MOTION_MAX_ASPECT_RATIO, MOTION_MIN_PALM_SPAN, MOTION_MAX_PALM_SPAN,
    MOTION_FINGER_LEN_MIN, MOTION_FINGER_LEN_MAX, MOTION_MIN_SPREAD,
    MOTION_MIN_SIZE, MOTION_MAX_BAD_FINGERS, MOTION_EDGE_MARGIN,
)


def _dbg(msg: str):
    """Print only when DEBUG_MODE is enabled."""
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
# TRIPLE-MODE HAND VALIDATION
#
# MODE 1 — ACQUISITION (tracking=False, motion_speed ignored):
#   Strict anatomical+geometric validation.
#   Rejects legs, shadows, objects, malformed detections.
#
# MODE 2 — TRACKING (tracking=True, motion_speed < MOTION_SPEED_THRESHOLD):
#   Relaxed validation. Trusts continuity.
#   Tolerates motion blur, landmark distortion, foreshortening.
#   PRIORITY: continuity > perfect geometry.
#
# MODE 3 — MOTION-AWARE (tracking=True, motion_speed >= MOTION_SPEED_THRESHOLD):
#   Ultra-relaxed validation. Active only when tracker already owns the hand
#   AND centroid speed indicates fast movement.
#   Tolerates heavy landmark deformation, aspect collapse, motion blur.
#   Nearly all geometric checks bypassed — only hard off-screen reject kept.
#   PRIORITY: continuity >> geometry (geometry almost irrelevant during motion).
# ══════════════════════════════════════════════════════════════

def validate_hand(
    lm,
    confidence: float,
    tracking: bool = False,
    motion_speed: float = 0.0,
) -> tuple[bool, str]:
    """
    Triple-mode hand validation.

    tracking=False              → strict acquisition mode.
    tracking=True, low speed   → relaxed tracking mode.
    tracking=True, high speed  → motion-aware ultra-relaxed mode.
    """
    in_motion = tracking and (motion_speed >= MOTION_SPEED_THRESHOLD)

    # ── Confidence gate ───────────────────────────────────────
    if in_motion:
        min_conf = MOTION_MIN_CONFIDENCE
    elif tracking:
        min_conf = TRACKING_MIN_CONFIDENCE
    else:
        min_conf = HAND_MIN_CONFIDENCE

    if confidence < min_conf:
        return False, f"low_confidence({confidence:.2f})"

    xs = np.array([l.x for l in lm])
    ys = np.array([l.y for l in lm])

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    # ── Edge rejection ────────────────────────────────────────
    if in_motion:
        # During fast motion: only hard off-screen rejection
        if x_min < MOTION_EDGE_MARGIN - 0.05 or x_max > 1.0 + 0.05 or \
                y_min < MOTION_EDGE_MARGIN - 0.05 or y_max > 1.0 + 0.05:
            return False, "off_screen_motion"
    elif tracking:
        edge = TRACKING_EDGE_MARGIN
        if (x_min < edge or x_max > 1.0 - edge or
                y_min < edge or y_max > 1.0 - edge):
            if x_min < 0.0 or x_max > 1.0 or y_min < 0.0 or y_max > 1.0:
                return False, "off_screen"
    else:
        edge = HAND_EDGE_MARGIN
        if (x_min < edge or x_max > 1.0 - edge or
                y_min < edge or y_max > 1.0 - edge):
            return False, "near_edge"

    bb_w = x_max - x_min
    bb_h = y_max - y_min
    diag = math.hypot(bb_w, bb_h)

    # ── Size check ────────────────────────────────────────────
    if in_motion:
        min_size = MOTION_MIN_SIZE
    elif tracking:
        min_size = TRACKING_MIN_SIZE
    else:
        min_size = HAND_MIN_SIZE

    if diag < min_size:
        return False, f"too_small({diag:.3f})"

    # ── Aspect ratio ──────────────────────────────────────────
    if in_motion:
        max_aspect = MOTION_MAX_ASPECT_RATIO
        if bb_h > 0:
            ratio = bb_w / bb_h
            if ratio > max_aspect or ratio < 1.0 / max_aspect:
                pass  # During fast motion: aspect alone never rejects
    elif tracking:
        max_aspect = TRACKING_MAX_ASPECT_RATIO
        if bb_h > 0:
            ratio = bb_w / bb_h
            if ratio > max_aspect or ratio < 1.0 / max_aspect:
                pass  # During tracking: aspect alone not enough to reject
    else:
        max_aspect = HAND_MAX_ASPECT_RATIO
        if bb_h > 0:
            ratio = bb_w / bb_h
            if ratio > max_aspect or ratio < 1.0 / max_aspect:
                return False, f"bad_aspect({ratio:.2f})"

    # ── Spread check ──────────────────────────────────────────
    if in_motion:
        min_spread = MOTION_MIN_SPREAD
    elif tracking:
        min_spread = TRACKING_MIN_SPREAD
    else:
        min_spread = HAND_MIN_SPREAD

    spread = math.hypot(xs.std(), ys.std())
    if spread < min_spread:
        return False, f"clustered({spread:.3f})"

    # ── Palm span ─────────────────────────────────────────────
    wrist    = lm[0]
    mid_mcp  = lm[9]
    palm_span = math.hypot(wrist.x - mid_mcp.x, wrist.y - mid_mcp.y)

    if in_motion:
        min_palm = MOTION_MIN_PALM_SPAN
        max_palm = MOTION_MAX_PALM_SPAN
    elif tracking:
        min_palm = TRACKING_MIN_PALM_SPAN
        max_palm = TRACKING_MAX_PALM_SPAN
    else:
        min_palm = HAND_MIN_PALM_SPAN
        max_palm = HAND_MAX_PALM_SPAN

    if palm_span < min_palm:
        return False, f"tiny_palm({palm_span:.3f})"
    if palm_span > max_palm:
        return False, f"huge_palm({palm_span:.3f})"

    # ── Finger length ratios ──────────────────────────────────
    if in_motion:
        flen_min = MOTION_FINGER_LEN_MIN
        flen_max = MOTION_FINGER_LEN_MAX
    elif tracking:
        flen_min = TRACKING_FINGER_LEN_MIN
        flen_max = TRACKING_FINGER_LEN_MAX
    else:
        flen_min = FINGER_LEN_MIN_RATIO
        flen_max = FINGER_LEN_MAX_RATIO

    bad_fingers = 0
    for mcp_i, tip_i in FINGER_MCP_TIP:
        mcp   = lm[mcp_i]
        tip   = lm[tip_i]
        flen  = math.hypot(mcp.x - tip.x, mcp.y - tip.y)
        ratio = flen / (palm_span + 1e-6)
        if ratio < flen_min or ratio > flen_max:
            bad_fingers += 1

    if in_motion:
        # All fingers may be blur-deformed during fast motion — only reject
        # if the entire detection looks structurally impossible (all 4 bad AND
        # spread also collapsed, caught earlier).
        if bad_fingers > MOTION_MAX_BAD_FINGERS:
            return False, f"all_fingers_bad_motion({bad_fingers})"
    elif tracking:
        if bad_fingers >= 4:
            return False, f"all_fingers_bad({bad_fingers})"
    else:
        if bad_fingers > 0:
            return False, f"bad_finger_len({bad_fingers})"

    # ── Inversion check (acquisition only) ───────────────────
    if not tracking:
        index_mcp      = lm[5]
        wrist_to_mcp_y = index_mcp.y - wrist.y
        if wrist_to_mcp_y > 0.30:
            return False, f"inverted_hand({wrist_to_mcp_y:.2f})"

    return True, "ok"


# ══════════════════════════════════════════════════════════════
# TEMPORAL VALIDATION — confirmation streaks
# ══════════════════════════════════════════════════════════════

class HandTemporalFilter:
    """
    Per-role temporal acceptance gate. States: ABSENT → PENDING → ACTIVE.

    Triple-mode: uses strict validation during ABSENT/PENDING (acquisition),
    switches to relaxed/motion-aware validation once ACTIVE (tracking).
    """

    def __init__(self, name: str):
        self.name         = name
        self._state       = "ABSENT"
        self._confirm_ctr = 0
        self._lose_ctr    = 0
        self._last_lm     = None

    def update(self, lm, confidence: float, motion_speed: float = 0.0):
        in_tracking = (self._state == "ACTIVE")

        if lm is not None:
            valid, reason = validate_hand(
                lm, confidence,
                tracking=in_tracking,
                motion_speed=motion_speed,
            )
        else:
            valid  = False
            reason = "not_detected"

        if valid:
            self._lose_ctr = 0
            if self._state == "ABSENT":
                self._state       = "PENDING"
                self._confirm_ctr = 1
            elif self._state == "PENDING":
                self._confirm_ctr += 1
                if self._confirm_ctr >= HAND_CONFIRM_FRAMES_NEEDED:
                    self._state = "ACTIVE"
                    print(f"✅ {self.name} hand confirmed")
            self._last_lm = lm
        else:
            self._confirm_ctr = 0
            if self._state == "ACTIVE":
                self._lose_ctr += 1
                _dbg(f"⚠️  {self.name} validation miss #{self._lose_ctr}: {reason} "
                     f"(speed={motion_speed:.4f})")
                if self._lose_ctr >= HAND_LOSE_FRAMES_NEEDED:
                    self._state    = "ABSENT"
                    self._last_lm  = None
                    self._lose_ctr = 0
                    print(f"❌ {self.name} hand lost")
                return self._last_lm if self._lose_ctr < HAND_LOSE_FRAMES_NEEDED else None
            elif self._state == "PENDING":
                self._state       = "ABSENT"
                self._confirm_ctr = 0

        return self._last_lm if self._state == "ACTIVE" else None

    def is_active(self):
        return self._state == "ACTIVE"

    def reset(self):
        self._state       = "ABSENT"
        self._confirm_ctr = 0
        self._lose_ctr    = 0
        self._last_lm     = None


right_filter = HandTemporalFilter("RIGHT")
left_filter  = HandTemporalFilter("LEFT")


# ══════════════════════════════════════════════════════════════
# PHYSICAL HAND TRACKING — centroid identity (not MP labels)
# ══════════════════════════════════════════════════════════════

def _hand_centroid(lm):
    xs = [l.x for l in lm]
    ys = [l.y for l in lm]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _centroid_dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class PhysicalHandSlot:
    """
    One persistent physical-hand instance.

    Role (Left/Right) is owned by this slot and resists brief MediaPipe flips
    via centroid continuity, movement history, and temporal label voting.

    Exposes current_speed for use by motion-aware validation.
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
        self.current_speed    = 0.0   # magnitude of last_velocity; fed to validator

    def _majority_label(self):
        if not self._label_history:
            return None
        left_votes  = self._label_history.count("Left")
        right_votes = self._label_history.count("Right")
        return "Left" if left_votes > right_votes else "Right"

    def _try_flip_role(self, majority: str, centroid):
        if majority == self.role:
            self._opposite_ctr = 0
            return

        spatial_flip = True
        if centroid is not None and self.last_centroid is not None:
            dist = _centroid_dist(centroid, self.last_centroid)
            if dist < TRACKER_CENTROID_JUMP_MAX:
                spatial_flip = False
            vx, vy = self.last_velocity
            if abs(vx) + abs(vy) > 1e-4 and self.last_centroid is not None:
                pred_x = self.last_centroid[0] + vx
                pred_y = self.last_centroid[1] + vy
                pred_dist = _centroid_dist(centroid, (pred_x, pred_y))
                if pred_dist < TRACKER_CENTROID_JUMP_MAX:
                    spatial_flip = False

        if spatial_flip:
            self._opposite_ctr += 1
        else:
            self._opposite_ctr = max(0, self._opposite_ctr - 1)

        if self._opposite_ctr >= ROLE_LOCK_FRAMES:
            old = self.role
            self.role = majority
            self._opposite_ctr = 0
            self._label_history = []
            print(f"🔄 Slot {self.slot_id} role flipped: {old} → {self.role}")

    def observe(self, lm, raw_label: str, confidence: float, now: float):
        centroid = _hand_centroid(lm)

        if self.last_centroid is not None:
            vx = centroid[0] - self.last_centroid[0]
            vy = centroid[1] - self.last_centroid[1]
            blended_vx = TRACKER_VELOCITY_BLEND * vx + (1.0 - TRACKER_VELOCITY_BLEND) * self.last_velocity[0]
            blended_vy = TRACKER_VELOCITY_BLEND * vy + (1.0 - TRACKER_VELOCITY_BLEND) * self.last_velocity[1]
            self.last_velocity = (blended_vx, blended_vy)
            self.current_speed = math.hypot(blended_vx, blended_vy)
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
                print(f"📌 Slot {self.slot_id} role assigned: {self.role}")
        else:
            self._try_flip_role(majority, centroid)

        self.last_centroid   = centroid
        self.last_lm         = lm
        self.last_confidence = confidence
        self.last_seen_time  = now
        self.miss_frames     = 0
        self.active          = True

    def mark_missed(self, now: float):
        self.miss_frames += 1
        # Speed decays toward zero during misses (no new centroid observation)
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
    """
    Routes detections to persistent physical slots via nearest-centroid matching.
    MediaPipe labels are hints only; slot role is the source of truth.

    Motion-priority: uses velocity-predicted centroid for matching during fast
    movement so ownership follows motion instead of dropping.

    Also exposes per-slot current_speed so motion-aware validation can adapt.
    """

    def __init__(self):
        self._slots = [PhysicalHandSlot(i) for i in range(TRACKER_MAX_INSTANCES)]

    def _match_threshold(self, slot: PhysicalHandSlot):
        if slot.active and slot.miss_frames > 0:
            return TRACKER_REACQUIRE_MAX_DIST
        return TRACKER_MATCH_MAX_DIST

    def _predicted_centroid(self, slot: PhysicalHandSlot):
        if slot.last_centroid is None:
            return None
        vx, vy = slot.last_velocity
        speed = abs(vx) + abs(vy)
        if speed < 1e-5:
            return slot.last_centroid
        return (
            slot.last_centroid[0] + vx,
            slot.last_centroid[1] + vy,
        )

    def _assign_detections(self, detections, now: float):
        available = list(range(len(self._slots)))
        pairs = []

        for det_idx, det in enumerate(detections):
            centroid = det["centroid"]
            best_slot = None
            best_dist = float("inf")
            for si in available:
                slot = self._slots[si]
                if not slot.active and slot.role is None and slot.last_centroid is None:
                    dist = 0.0
                elif slot.last_centroid is not None:
                    dist_actual = _centroid_dist(centroid, slot.last_centroid)
                    pred = self._predicted_centroid(slot)
                    dist_pred = _centroid_dist(centroid, pred) if pred else dist_actual
                    dist = min(dist_actual, dist_pred)
                else:
                    continue
                thresh = self._match_threshold(slot)
                if dist < thresh and dist < best_dist:
                    best_dist = dist
                    best_slot = si
            if best_slot is not None:
                pairs.append((det_idx, best_slot, best_dist))

        pairs.sort(key=lambda p: p[2])
        used_det = set()
        used_slot = set()
        assignment = {}
        for det_idx, slot_idx, _ in pairs:
            if det_idx in used_det or slot_idx in used_slot:
                continue
            assignment[det_idx] = slot_idx
            used_det.add(det_idx)
            used_slot.add(slot_idx)

        for det_idx, det in enumerate(detections):
            if det_idx in assignment:
                continue
            for si in available:
                if si not in used_slot:
                    assignment[det_idx] = si
                    used_slot.add(si)
                    break

        for det_idx, slot_idx in assignment.items():
            det = detections[det_idx]
            self._slots[slot_idx].observe(
                det["lm"], det["raw_label"], det["confidence"], now
            )

        for si, slot in enumerate(self._slots):
            if si not in used_slot:
                if slot.active:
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

        _dbg(f"🏃 speeds — R:{raw_right_speed:.4f}  L:{raw_left_speed:.4f}")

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

    Pipeline:
      1. Match detections to persistent physical slots (centroid identity).
         Motion-priority: velocity-predicted centroid used for fast-movement matching.
      2. Stabilize role per slot (anti-flip; MP label is advisory only).
      3. Route slot outputs by committed role, not raw MediaPipe label.
      4. Run temporal confirmation filters per role.
         Triple-mode: strict acquisition → relaxed tracking → motion-aware ultra-relaxed.

    Returns:
        right_lm, left_lm — validated landmarks or None
    """
    (
        raw_right_lm, raw_right_conf, raw_right_speed,
        raw_left_lm,  raw_left_conf,  raw_left_speed,
    ) = _tracking_engine.process(results)

    right_lm = right_filter.update(raw_right_lm, raw_right_conf, motion_speed=raw_right_speed)
    left_lm  = left_filter.update(raw_left_lm,   raw_left_conf,  motion_speed=raw_left_speed)

    return right_lm, left_lm