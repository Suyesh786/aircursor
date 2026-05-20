# ══════════════════════════════════════════════════════════════
# config.py — All constants and tunable parameters
# ══════════════════════════════════════════════════════════════

# ── Debug ─────────────────────────────────────────────────────
DEBUG_MODE = False   # True → detailed realtime logging; False → quiet loops

# ── Webcam ────────────────────────────────────────────────────
CAM_INDEX        = 0
CAM_WIDTH        = 960
CAM_HEIGHT       = 540

# ── MediaPipe ─────────────────────────────────────────────────
MP_MAX_HANDS               = 2
MP_MODEL_COMPLEXITY        = 1
MP_MIN_DETECTION_CONFIDENCE = 0.65
MP_MIN_TRACKING_CONFIDENCE  = 0.55

# ── Frame skip ────────────────────────────────────────────────
MEDIAPIPE_EVERY_N_FRAMES = 2

# ── Smoothing (EMA) ───────────────────────────────────────────
EMA_ALPHA = 0.5
DEAD_ZONE = 6

# ── Sensitivity / mapping ─────────────────────────────────────
FRAME_MARGIN_X = 0.25
FRAME_MARGIN_Y = 0.25

# ── Hand validation — ACQUISITION (strict) ───────────────────
HAND_MIN_SIZE         = 0.10
HAND_MIN_SPREAD       = 0.025
HAND_MAX_ASPECT_RATIO = 3.5
HAND_MAX_PALM_SPAN    = 0.55
HAND_MIN_PALM_SPAN    = 0.04
HAND_MIN_CONFIDENCE   = 0.72
HAND_EDGE_MARGIN      = 0.02
FINGER_LEN_MIN_RATIO  = 0.25
FINGER_LEN_MAX_RATIO  = 2.20

# ── Hand validation — TRACKING (relaxed) ─────────────────────
TRACKING_MIN_CONFIDENCE   = 0.45
TRACKING_EDGE_MARGIN      = 0.005
TRACKING_MAX_ASPECT_RATIO = 5.0
TRACKING_MIN_PALM_SPAN    = 0.02
TRACKING_MAX_PALM_SPAN    = 0.70
TRACKING_FINGER_LEN_MIN   = 0.10
TRACKING_FINGER_LEN_MAX   = 3.00
TRACKING_MIN_SPREAD       = 0.010
TRACKING_MIN_SIZE         = 0.06

# ── Hand validation — MOTION-AWARE (ultra-relaxed during fast motion) ──────
# Applied on top of TRACKING mode when motion speed is high.
MOTION_SPEED_THRESHOLD        = 0.018   # centroid speed (normalized) to trigger motion mode
MOTION_MIN_CONFIDENCE         = 0.30    # very permissive during fast motion
MOTION_MAX_ASPECT_RATIO       = 7.0     # severe deformation tolerated
MOTION_MIN_PALM_SPAN          = 0.012   # foreshortened/blurred palm OK
MOTION_MAX_PALM_SPAN          = 0.85    # extended/blurred palm OK
MOTION_FINGER_LEN_MIN         = 0.05    # heavily curled/blurred finger OK
MOTION_FINGER_LEN_MAX         = 4.00    # stretched/blurred finger OK
MOTION_MIN_SPREAD             = 0.006   # tight/blurred cluster OK
MOTION_MIN_SIZE               = 0.04    # smaller apparent size OK
MOTION_MAX_BAD_FINGERS        = 4       # all fingers may be distorted — still OK
MOTION_EDGE_MARGIN            = 0.0     # only off-screen rejects

# MCP → TIP index pairs for each finger
FINGER_MCP_TIP = [
    (5, 8),    # index
    (9, 12),   # middle
    (13, 16),  # ring
    (17, 20),  # pinky
]

# ── Temporal filtering ────────────────────────────────────────
HAND_CONFIRM_FRAMES_NEEDED = 2
HAND_LOSE_FRAMES_NEEDED    = 8

# ── Handedness stabilization ──────────────────────────────────
ROLE_CONFIRM_FRAMES = 5
ROLE_LOCK_FRAMES    = 10

# ── Physical hand tracker (centroid identity) ─────────────────
TRACKER_MAX_INSTANCES       = 2
TRACKER_MATCH_MAX_DIST      = 0.32
TRACKER_REACQUIRE_MAX_DIST  = 0.50
TRACKER_MEMORY_TIMEOUT_SEC  = 0.75
TRACKER_CENTROID_JUMP_MAX   = 0.45
TRACKER_VELOCITY_BLEND      = 0.55
TRACKER_ROLE_INIT_FRAMES    = 2

# ── Activation ───────────────────────────────────────────────
ACTIVATION_HOLD_SEC = 0.7

# ── Pinch timing ─────────────────────────────────────────────
PINCH_PHASE1_SEC      = 0.40
PINCH_PHASE2_SEC      = 0.50
PINCH_THRESHOLD_ENTER = 0.055
PINCH_THRESHOLD_EXIT  = 0.085

# ── Drag ─────────────────────────────────────────────────────
DRAG_RELEASE_FRAMES_NEEDED = 4

# ── Cursor debounce ───────────────────────────────────────────
CURSOR_DEBOUNCE_FRAMES = 2

# ── Cursor session persistence ────────────────────────────────
CURSOR_TRACK_LOSS_TIMEOUT      = 1.2
CURSOR_SESSION_GRACE_FRAMES    = 22
RIGHT_HAND_ABSENT_GRACE_FRAMES = 25
RIGHT_HAND_ABSENT_TIMEOUT_SEC  = 1.5
SMOOTHING_RESET_DELAY_FRAMES   = 18
CURSOR_PREDICT_MAX_FRAMES      = 12
CURSOR_PREDICT_DECAY           = 0.90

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