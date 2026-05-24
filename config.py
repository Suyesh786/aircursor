# ══════════════════════════════════════════════════════════════
# config.py — All constants and tunable parameters
# ══════════════════════════════════════════════════════════════

# ── Debug ─────────────────────────────────────────────────────
DEBUG_MODE = False

# ── Webcam ────────────────────────────────────────────────────
CAM_INDEX        = 0
CAM_WIDTH        = 640
CAM_HEIGHT       = 480

# ── MediaPipe ─────────────────────────────────────────────────
MP_MAX_HANDS               = 2
MP_MODEL_COMPLEXITY        = 0
MP_MIN_DETECTION_CONFIDENCE = 0.55
MP_MIN_TRACKING_CONFIDENCE  = 0.45

# ── Frame skip ────────────────────────────────────────────────
MEDIAPIPE_EVERY_N_FRAMES = 1

# ── One-Euro Filter ───────────────────────────────────────────
ONE_EURO_FREQ       = 30.0   # nominal camera frequency
ONE_EURO_MINCUTOFF  = 1.0    # lower = smoother at slow movement
ONE_EURO_BETA       = 0.007  # higher = more responsive during fast motion
ONE_EURO_DCUTOFF    = 1.0    # derivative cutoff

DEAD_ZONE = 5

# ── Sensitivity / mapping ─────────────────────────────────────
FRAME_MARGIN_X = 0.25
FRAME_MARGIN_Y = 0.25

# ── Hand validation — ACQUISITION (relaxed enough to be fast) ─
HAND_MIN_SIZE         = 0.08
HAND_MIN_SPREAD       = 0.018
HAND_MAX_ASPECT_RATIO = 4.5
HAND_MAX_PALM_SPAN    = 0.65
HAND_MIN_PALM_SPAN    = 0.03
HAND_MIN_CONFIDENCE   = 0.60
HAND_EDGE_MARGIN      = 0.01
FINGER_LEN_MIN_RATIO  = 0.15
FINGER_LEN_MAX_RATIO  = 2.80

# ── Hand validation — TRACKING (very relaxed, trust continuity) ─
TRACKING_MIN_CONFIDENCE   = 0.30
TRACKING_EDGE_MARGIN      = 0.0
TRACKING_MAX_ASPECT_RATIO = 6.0
TRACKING_MIN_PALM_SPAN    = 0.015
TRACKING_MAX_PALM_SPAN    = 0.80
TRACKING_FINGER_LEN_MIN   = 0.06
TRACKING_FINGER_LEN_MAX   = 3.50
TRACKING_MIN_SPREAD       = 0.006
TRACKING_MIN_SIZE         = 0.04

# MCP → TIP index pairs for each finger
FINGER_MCP_TIP = [
    (5, 8),    # index
    (9, 12),   # middle
    (13, 16),  # ring
    (17, 20),  # pinky
]

# ── Temporal filtering ────────────────────────────────────────
HAND_CONFIRM_FRAMES_NEEDED = 1
HAND_LOSE_FRAMES_NEEDED    = 14

# ── Handedness stabilization ──────────────────────────────────
ROLE_CONFIRM_FRAMES = 4
ROLE_LOCK_FRAMES    = 8

# ── Physical hand tracker (centroid identity) ─────────────────
TRACKER_MAX_INSTANCES       = 2
TRACKER_MATCH_MAX_DIST      = 0.30
TRACKER_REACQUIRE_MAX_DIST  = 0.55
TRACKER_MEMORY_TIMEOUT_SEC  = 1.0
TRACKER_CENTROID_JUMP_MAX   = 0.50
TRACKER_VELOCITY_BLEND      = 0.50
TRACKER_ROLE_INIT_FRAMES    = 2

# ── Activation ───────────────────────────────────────────────
ACTIVATION_HOLD_SEC = 0.5

# ── Pinch timing ─────────────────────────────────────────────
PINCH_PHASE1_SEC      = 0.40
PINCH_PHASE2_SEC      = 0.50
PINCH_THRESHOLD_ENTER = 0.055
PINCH_THRESHOLD_EXIT  = 0.085

# ── Drag ─────────────────────────────────────────────────────
DRAG_RELEASE_FRAMES_NEEDED = 4

# ── Cursor debounce ───────────────────────────────────────────
CURSOR_DEBOUNCE_FRAMES = 1

# ── Cursor session persistence ────────────────────────────────
CURSOR_TRACK_LOSS_TIMEOUT      = 1.5
CURSOR_SESSION_GRACE_FRAMES    = 30
RIGHT_HAND_ABSENT_GRACE_FRAMES = 30
RIGHT_HAND_ABSENT_TIMEOUT_SEC  = 2.0
SMOOTHING_RESET_DELAY_FRAMES   = 18
CURSOR_PREDICT_MAX_FRAMES      = 14
CURSOR_PREDICT_DECAY           = 0.88

# ── Left-hand system control ──────────────────────────────────
MIDDLE_PINCH_THRESHOLD = 0.07
SYSTEM_Y_THRESHOLD     = 0.018
SYSTEM_EVENT_COOLDOWN  = 0.15

# ── Colors (UI) ───────────────────────────────────────────────
PHASE1_COLOR     = (0,   230, 255)
PHASE2_COLOR     = (80,  60,  255)
PHASE_DONE_COLOR = (50,  255, 120)

# ── Overlay / UI ─────────────────────────────────────────────
OVERLAY_RADIUS = 28
OVERLAY_THICK  = 4

# System mode vertical bar (right edge of preview)
SYSTEM_BAR_X_OFFSET = 50
SYSTEM_BAR_TOP      = 60
SYSTEM_BAR_BOTTOM_PAD = 60
SYSTEM_BAR_WIDTH    = 14