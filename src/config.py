# ══════════════════════════════════════════════════════════════
# src/config.py
# Central configuration for the ASL Translation System
# Production model: ASLTransformerV5
# ══════════════════════════════════════════════════════════════

from pathlib import Path

# ── Project root ───────────────────────────────────────────
ROOT = Path(__file__).parent.parent

# ── Paths ──────────────────────────────────────────────────
CHECKPOINT_PATH = ROOT / 'checkpoints' / 'best_model_v5.pt'
MEAN_PATH       = ROOT / 'logs'        / 'train_mean_v5.npy'
STD_PATH        = ROOT / 'logs'        / 'train_std_v5.npy'
SIGN_MAP_PATH   = ROOT / 'data' / 'asl-signs' / \
                  'sign_to_prediction_index_map.json'

# ── Model architecture ─────────────────────────────────────
INPUT_DIM  = 690
D_MODEL    = 256
N_HEADS    = 8
N_LAYERS   = 4
D_FF       = 1024
N_CLASSES  = 250
T_MAX      = 64
DROPOUT    = 0.3

# ── Model switcher ─────────────────────────────────────────
# ACTIVE_MODEL selects which checkpoint to load at boot.
# Switch at runtime via the /switch_model endpoint.
ACTIVE_MODEL = 'exp8'  # 'v5', 'exp7', or '6b'

MODEL_CONFIGS = {
    'v5': {
        'name':            'ASL v5 — 250 classes (67-sign subset)',
        'checkpoint':      ROOT / 'checkpoints' / 'best_model_v5.pt',
        'n_classes':       250,
        'use_subset':      True,       # restrict to CONVERSATIONAL_SUBSET
        'idx_from_ckpt':   False,      # load idx_to_sign from external JSON
    },
    'exp7': {
        'name':            'ASL Exp7 — finetuned with ASL Citizen',
        'checkpoint':      ROOT / 'checkpoints' / 'best_model_exp7.pt',
        'n_classes':       250,
        'use_subset':      True,       # still use 67-sign conversational filter
        'idx_from_ckpt':   False,      # same 250-class mapping as Google ISLR
    },
    '6b': {
        'name':            'ASL 6b — 74 classes (merged pairs)',
        'checkpoint':      ROOT / 'checkpoints' / 'best_model_6b.pt',
        'n_classes':       74,
        'use_subset':      False,      # no subset filter
        'idx_from_ckpt':   True,       # load idx_to_sign from checkpoint
    },
    'exp8': {
        'name':          'ASL Exp8 — Personal finetuned',
        'checkpoint':    ROOT / 'checkpoints' / 'best_model_exp8.pt',
        'n_classes':     250,
        'use_subset':    True,
        'idx_from_ckpt': False,
    },
}

# ── Landmark selection ─────────────────────────────────────
N_LANDMARKS = 115
N_FEATURES  = 345   # per frame, position only
N_FEATURES_V5 = 690 # per frame, position + velocity

# Pose landmark indices (0-based within pose group)
POSE_LANDMARKS = list(range(33))

# Left hand landmark indices
LEFT_HAND_LANDMARKS = list(range(21))

# Right hand landmark indices
RIGHT_HAND_LANDMARKS = list(range(21))

# Selected face landmark indices (MediaPipe face mesh indices)
FACE_LANDMARKS = [
    # Left eyebrow
    107, 105, 66, 63, 70,
    # Right eyebrow
    336, 334, 293, 296, 300,
    # Left eye
    33, 160, 158, 133, 153, 144,
    # Right eye
    362, 385, 387, 263, 373, 380,
    # Upper lip
    61, 40, 0, 267, 291,
    # Lower lip
    146, 17, 375,
    # Inner lip
    78, 82, 13, 312, 308, 14,
    # Nose
    1, 2, 98, 327,
]

# Shoulder landmark indices within pose (for normalisation)
LEFT_SHOULDER_IDX  = 11
RIGHT_SHOULDER_IDX = 12

# ── Normalisation ──────────────────────────────────────────
SHOULDER_EPS = 1e-5   # prevent division by zero
CLIP_VALUE   = 10.0   # z-score clip after standardisation

# ── Temporal ───────────────────────────────────────────────
T_FRAMES = 64         # fixed sequence length

# ── Inference / sliding window ─────────────────────────────
STRIDE_FRAMES       = 8     # frames between predictions
CONFIDENCE_THRESHOLD = 0.50  # Lowered from 0.70 for initial testing
COOLDOWN_FRAMES     = 15    # minimum frames between same-sign emissions
MIN_STABLE_FRAMES    = 2     # Reduced from 3 for better responsiveness at 30 FPS

# ── Sentence boundary ──────────────────────────────────────
SENTENCE_PAUSE_SEC  = 2.0   # seconds of silence to trigger translation
MAX_GLOSS_BUFFER    = 10    # maximum glosses before forced translation

# ── Camera ─────────────────────────────────────────────────
# Options:
#   0                          → default local webcam
#   "http://IP:PORT/video"     → phone IP camera stream
#   "path/to/video.mp4"        → video file
CAMERA_SOURCE = 0 
CAMERA_WIDTH  = 640
CAMERA_HEIGHT = 480
CAMERA_FPS    = 30

# ── Text-to-Speech ─────────────────────────────────────────
# Backend options:
#   'espeak'  → pyttsx3 + espeak (default, works offline)
#               Install: sudo apt install espeak
#               Install: pip install pyttsx3
#   'gtts'    → Google TTS + mpg123 (needs internet)
#               Install: pip install gtts
#               Install: sudo apt install mpg123
TTS_BACKEND   = 'espeak'
TTS_ENABLED   = False     # can be toggled from UI
TTS_RATE      = 150      # words per minute (espeak only)
TTS_VOLUME    = 0.9      # 0.0 to 1.0 (espeak only)

# ── LM Studio translation server ───────────────────────────
LM_STUDIO_URL    = "http://localhost:1234/v1/chat/completions"
LM_STUDIO_MODEL  = "local-model"   # model name as shown in LM Studio
LM_TEMPERATURE   = 0.3
LM_MAX_TOKENS    = 100

TRANSLATION_SYSTEM_MESSAGE = (
    "You are an ASL (American Sign Language) interpreter. "
    "ASL has different grammar than English — it drops articles, "
    "uses topic-comment structure, and relies on spatial grammar. "
    "Signs are given in uppercase. Convert them to natural English. "
    "Be concise. Output only the English sentence."
)

TRANSLATION_PROMPT_TEMPLATE = (
    "Convert these ASL glosses to natural English.\n\n"
    "ASL glosses: HELLO HUNGRY WATER PLEASE\n"
    "English: Hello, I am hungry. Can I have some water please?\n\n"
    "ASL glosses: THANKYOU HAPPY\n"
    "English: Thank you, I am happy.\n\n"
    "ASL glosses: BOY FISH EAT TOMORROW\n"
    "English: The boy will eat fish tomorrow.\n\n"
    "ASL glosses: WHERE MOM GO\n"
    "English: Where did mom go?\n\n"
    "ASL glosses: GIRL DANCE HAPPY SMILE\n"
    "English: The girl is dancing happily and smiling.\n\n"
    "ASL glosses: {glosses}\n"
    "English:"
)

# ── Conversational subset (67 signs) ───────────────────────
CONVERSATIONAL_SUBSET = [
    # Greetings
    'hello', 'bye', 'yes', 'no', 'please', 'thankyou',
    # People
    'mom', 'dad', 'boy', 'girl', 'man',
    'brother', 'uncle', 'aunt', 'grandma',
    # Animals
    'bird', 'pig', 'cow', 'tiger', 'horse',
    'elephant', 'lion', 'frog', 'zebra', 'wolf',
    # Food and drink
    'drink', 'water', 'milk', 'apple', 'carrot', 'fish', 'cereal',
    # Actions
    'go', 'jump', 'dance', 'find', 'look',
    'read', 'talk', 'think', 'open', 'close',
    # Emotions
    'happy', 'sad', 'mad', 'cry', 'smile',
    'sick', 'hungry', 'thirsty',
    # Descriptors
    'clean', 'hot', 'wet', 'dry', 'loud', 'quiet', 'fast', 'cute',
    # Questions
    'who', 'where', 'why',
    # Time
    'now', 'later', 'tomorrow', 'yesterday', 'morning', 'night',
]

# ── Display ────────────────────────────────────────────────
DISPLAY_TOP_K         = 3     # number of top predictions to show
DISPLAY_FONT_SCALE    = 0.7
DISPLAY_THICKNESS     = 2

# ── ROCm / AMD ─────────────────────────────────────────────
import os
os.environ['HSA_OVERRIDE_GFX_VERSION'] = '11.0.0'