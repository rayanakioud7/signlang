# ══════════════════════════════════════════════════════════════
# app/config.py
# Central configuration for the ASL Translation Desktop App
# ══════════════════════════════════════════════════════════════

from pathlib import Path

# ── Project root ───────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent

# ── Paths ──────────────────────────────────────────────────
CHECKPOINT_PATH = ROOT / 'checkpoints' / 'best_model_exp11.pt'
MEAN_PATH       = ROOT / 'logs' / 'train_mean_v5.npy'
STD_PATH        = ROOT / 'logs' / 'train_std_v5.npy'
SIGN_MAP_PATH   = ROOT / 'data' / 'sign_to_prediction_index_map.json'
PERSONAL_RAW    = ROOT / 'data' / 'personal_raw'

# ── Model architecture ─────────────────────────────────────
INPUT_DIM  = 690
D_MODEL    = 512
N_HEADS    = 8
N_LAYERS   = 6
D_FF       = 2048
N_CLASSES  = 250
T_MAX      = 64
DROPOUT    = 0.3

# ── Landmark selection ─────────────────────────────────────
FACE_LANDMARKS = [
    107, 105, 66, 63, 70,
    336, 334, 293, 296, 300,
    33, 160, 158, 133, 153, 144,
    362, 385, 387, 263, 373, 380,
    61, 40, 0, 267, 291,
    146, 17, 375,
    78, 82, 13, 312, 308, 14,
    1, 2, 98, 327,
]
POSE_LANDMARKS       = list(range(33))
LEFT_HAND_LANDMARKS  = list(range(21))
RIGHT_HAND_LANDMARKS = list(range(21))

LEFT_SHOULDER_IDX  = 11
RIGHT_SHOULDER_IDX = 12
SHOULDER_EPS       = 1e-5
CLIP_VALUE         = 10.0

# ── Inference ──────────────────────────────────────────────
STRIDE_FRAMES        = 4     # inference every 4 camera frames
CONFIDENCE_THRESHOLD = 0.60  # suppression floor (below = ignore)
COOLDOWN_FRAMES      = 20    # per-sign cooldown (frames)
MIN_STABLE_FRAMES    = 4     # consecutive windows before emission
SENTENCE_PAUSE_SEC   = 5   # pause before sentence flush
MAX_GLOSS_BUFFER     = 15    # max glosses before forced flush
MIN_EMISSION_GAP     = 6     # min frames between ANY two emissions

# ── Camera ─────────────────────────────────────────────────
CAMERA_INDEX  = 0
CAMERA_WIDTH  = 640
CAMERA_HEIGHT = 480
CAMERA_FPS    = 30

# ── Display ────────────────────────────────────────────────
DISPLAY_TOP_K = 3

# ── TTS ────────────────────────────────────────────────────
TTS_ENABLED = False

# ── Deployment vocabulary (237 signs) ──────────────────────
# Based on error analysis of Experiment 11.
# Signs removed: kitty (0%), glasswindow (9.5%), hide (21.6%)
# Signs merged at inference: wake→awake, lips→mouth,
#                            scissors→cut

EXCLUDED_SIGNS = {
    'kitty',
    'glasswindow',
    'hide',
}

SIGN_MERGES = {
    'wake':     'awake',
    'lips':     'mouth',
    'scissors': 'cut',
}

# Original 67 conversational signs for subset evaluation
CONVERSATIONAL_SUBSET = [
    'hello', 'bye', 'yes', 'no', 'please', 'thankyou',
    'mom', 'dad', 'boy', 'girl', 'man',
    'brother', 'uncle', 'aunt', 'grandma',
    'bird', 'pig', 'cow', 'tiger', 'horse',
    'elephant', 'lion', 'frog', 'zebra', 'wolf',
    'drink', 'water', 'milk', 'apple', 'carrot', 'fish', 'cereal',
    'go', 'jump', 'dance', 'find', 'look',
    'read', 'talk', 'think', 'open', 'close',
    'happy', 'sad', 'mad', 'cry', 'smile',
    'sick', 'hungry', 'thirsty',
    'clean', 'hot', 'wet', 'dry', 'loud', 'quiet', 'fast', 'cute',
    'who', 'where', 'why',
    'now', 'later', 'tomorrow', 'yesterday', 'morning', 'night',
]