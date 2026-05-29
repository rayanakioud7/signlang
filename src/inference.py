# ══════════════════════════════════════════════════════════════
# src/inference.py
# Real-time ASL sign recognition and conversation pipeline
#
# Architecture:
#   Preprocessor      → extract + normalise landmarks per frame
#   WindowInference   → run model on sliding window
#   StateMachine      → emit stable glosses from raw predictions
#   GlossAccumulator  → collect glosses, detect sentence boundary
#   Translator        → send gloss sequence to LM Studio
#   run_inference()   → main loop connecting everything
# ══════════════════════════════════════════════════════════════

import os
import json
import time
import threading
import collections
import requests
from pathlib import Path
from typing import Optional


import cv2

os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
os.environ['QT_LOGGING_RULES'] = '*.debug=false;qt.qpa.*=false'
import numpy as np
import mediapipe as mp

# Standard solution access
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# Helpers for cleaner code
MpHolistic = mp_holistic.Holistic
FACEMESH_CONTOURS = mp_holistic.FACEMESH_CONTOURS
POSE_CONNECTIONS = mp_holistic.POSE_CONNECTIONS
HAND_CONNECTIONS = mp_holistic.HAND_CONNECTIONS


import torch

os.environ['HSA_OVERRIDE_GFX_VERSION'] = '11.0.0'

from src.config import (
    # Paths
    CHECKPOINT_PATH, MEAN_PATH, STD_PATH, SIGN_MAP_PATH,
    # Model
    INPUT_DIM, T_MAX,
    # Model switcher
    MODEL_CONFIGS, ACTIVE_MODEL,
    # Landmarks
    FACE_LANDMARKS, POSE_LANDMARKS,
    LEFT_HAND_LANDMARKS, RIGHT_HAND_LANDMARKS,
    # Normalisation
    SHOULDER_EPS, CLIP_VALUE,
    # Inference
    STRIDE_FRAMES, CONFIDENCE_THRESHOLD,
    COOLDOWN_FRAMES, MIN_STABLE_FRAMES,
    # Sentence
    SENTENCE_PAUSE_SEC, MAX_GLOSS_BUFFER,
    # Camera
    CAMERA_SOURCE, CAMERA_WIDTH, CAMERA_HEIGHT,
    # LM Studio
    LM_STUDIO_URL, LM_STUDIO_MODEL,
    LM_TEMPERATURE, LM_MAX_TOKENS,
    TRANSLATION_SYSTEM_MESSAGE,
    TRANSLATION_PROMPT_TEMPLATE,
    # Subset
    CONVERSATIONAL_SUBSET,
    # Display
    DISPLAY_TOP_K,
)
from src.model import load_model


# ══════════════════════════════════════════════════════════════
# 1. PREPROCESSOR
# ══════════════════════════════════════════════════════════════

class Preprocessor:
    """
    Converts raw MediaPipe results into a (T_MAX, 690) window
    ready for the model.

    Maintains:
        - A rolling frame buffer of T_MAX frames
        - Previous frame position vector (for velocity)
        - Standardisation statistics from training
    """

    # Shoulder indices within the 115-landmark array
    # Order: 40 face + 33 pose + 21 left_hand + 21 right_hand
    # Left shoulder  = pose landmark 11 → index 40 + 11 = 51
    # Right shoulder = pose landmark 12 → index 40 + 12 = 52
    _IDX_LEFT_SHOULDER  = 51
    _IDX_RIGHT_SHOULDER = 52

    def __init__(self, mean_path: Path, std_path: Path):
        # Standardisation stats from training
        self.mean = np.load(mean_path).astype(np.float32)  # (690,)
        self.std  = np.load(std_path).astype(np.float32)   # (690,)

        # Rolling buffer: each entry is a (690,) feature vector
        # Initialised to zeros (= padding)
        self._buffer = collections.deque(
            [np.zeros(INPUT_DIM, dtype=np.float32)] * T_MAX,
            maxlen=T_MAX,
        )

        # Previous frame position vector for velocity computation
        self._prev_pos = np.zeros(345, dtype=np.float32)

        # Build the landmark extraction order once
        # This must match LANDMARK_SPEC in etl_production.py exactly
        self._landmark_spec = []
        for idx in FACE_LANDMARKS:
            self._landmark_spec.append(('face', idx))
        for idx in POSE_LANDMARKS:
            self._landmark_spec.append(('pose', idx))
        for idx in LEFT_HAND_LANDMARKS:
            self._landmark_spec.append(('left_hand', idx))
        for idx in RIGHT_HAND_LANDMARKS:
            self._landmark_spec.append(('right_hand', idx))

    def _extract_raw(self, results) -> np.ndarray:
        """
        Extract 115 landmarks from MediaPipe Holistic results.

        Returns:
            arr: (115, 3) float32 — raw x,y,z coordinates
                 NaN where landmark was not detected
        """
        arr = np.full((115, 3), np.nan, dtype=np.float32)

        # Helper: safely read one landmark
        def _read(landmark_list, idx):
            if landmark_list is None:
                return  # body part not detected
            lm = landmark_list.landmark[idx]
            return lm.x, lm.y, lm.z

        # Map MediaPipe result objects by type name
        sources = {
            'face':       results.face_landmarks,
            'pose':       results.pose_landmarks,
            'left_hand':  results.left_hand_landmarks,
            'right_hand': results.right_hand_landmarks,
        }

        for i, (lm_type, lm_idx) in enumerate(self._landmark_spec):
            lm_list = sources[lm_type]
            if lm_list is None:
                continue  # leave as NaN — will be filled below
            lm = lm_list.landmark[lm_idx]
            arr[i] = [lm.x, lm.y, lm.z]

        return arr

    def _impute(self, arr: np.ndarray) -> np.ndarray:
        """
        Replace NaN landmarks with 0.0.
        Real-time forward-fill is handled implicitly because
        _prev_pos carries the last known good position vector.
        Missing landmarks in the raw (115,3) array are set to 0.0
        here. The velocity computation will naturally be 0 for
        those landmarks since pos - prev_pos = 0 - 0 = 0.
        """
        return np.nan_to_num(arr, nan=0.0)

    def _normalise(self, arr: np.ndarray) -> np.ndarray:
        """
        Apply shoulder-relative normalisation.

        Translate: subtract shoulder midpoint
        Scale:     divide by shoulder-to-shoulder distance

        Args:
            arr: (115, 3) — raw coordinates

        Returns:
            arr: (115, 3) — normalised coordinates
        """
        l_sh = arr[self._IDX_LEFT_SHOULDER]   # (3,)
        r_sh = arr[self._IDX_RIGHT_SHOULDER]  # (3,)

        anchor = (l_sh + r_sh) / 2.0
        scale  = np.linalg.norm(l_sh - r_sh)
        scale  = max(scale, SHOULDER_EPS)

        return (arr - anchor) / scale

    def _build_position_vector(self, arr: np.ndarray) -> np.ndarray:
        """
        Build grouped position vector from normalised landmarks.

        Layout: [x_0..x_114 | y_0..y_114 | z_0..z_114]

        Args:
            arr: (115, 3)

        Returns:
            pos: (345,)
        """
        return np.concatenate(
            [arr[:, 0], arr[:, 1], arr[:, 2]]
        ).astype(np.float32)

    def update(self, results) -> None:
        """
        Process one MediaPipe frame and add it to the buffer.

        Args:
            results: mediapipe Holistic results object
        """
        # Extract raw landmarks
        arr = self._extract_raw(results)

        # Impute missing landmarks using previous frame
        arr = self._impute(arr)

        # Normalise
        arr = self._normalise(arr)

        # Build position vector (345,)
        pos = self._build_position_vector(arr)

        # Build velocity vector (345,)
        vel = pos - self._prev_pos

        # Update previous position
        self._prev_pos = pos.copy()

        # Concatenate [position | velocity] → (690,)
        feature_vector = np.concatenate([pos, vel]).astype(np.float32)

        # Add to rolling buffer
        self._buffer.append(feature_vector)

    def get_window(self) -> np.ndarray:
        """
        Return the current T_MAX-frame window as a numpy array.

        Returns:
            window: (64, 690) float32 — standardised, padding preserved
        """
        # Stack buffer → (64, 690)
        # IMPORTANT: .copy() prevents in-place modification of self._buffer.
        # Without it, standardisation writes back through numpy views,
        # causing double-standardisation on subsequent calls.
        window = np.array(self._buffer, dtype=np.float32).copy()

        # Identify real frames (non-zero)
        frame_is_real = (window != 0.0).any(axis=1)  # (64,)

        # Apply standardisation (only to real frames)
        window[frame_is_real] -= self.mean
        window[frame_is_real] /= self.std
        np.clip(window, -CLIP_VALUE, CLIP_VALUE, out=window)

        # Restore padding frames to zero
        window[~frame_is_real] = 0.0

        return window

    def reset(self):
        """Reset buffer and velocity state."""
        self._buffer = collections.deque(
            [np.zeros(INPUT_DIM, dtype=np.float32)] * T_MAX,
            maxlen=T_MAX,
        )
        self._prev_pos = np.zeros(345, dtype=np.float32)


# ══════════════════════════════════════════════════════════════
# 2. WINDOW INFERENCE
# ══════════════════════════════════════════════════════════════

class WindowInference:
    """
    Runs ASLTransformerV5 on a (64, 690) window.

    Supports two modes based on MODEL_CONFIGS:
        v5: 250 classes, 67-sign conversational subset filter
        6b: 74 classes, no subset filter, idx_to_sign from checkpoint
    """

    def __init__(self, device: torch.device, model_key: str = None):
        self.device = device
        self._model_key = model_key or ACTIVE_MODEL
        self._load_for_key(self._model_key)

    def _load_for_key(self, key: str):
        """Load model and sign map for the given model key."""
        cfg = MODEL_CONFIGS[key]
        self._model_key = key

        print(f"[WindowInference] Loading model '{key}': {cfg['name']}")

        # Load model
        self.model = load_model(cfg['checkpoint'], self.device)

        # Load sign map
        if cfg['idx_from_ckpt']:
            # 6b: idx_to_sign is stored inside the checkpoint
            ckpt = torch.load(
                cfg['checkpoint'],
                map_location=self.device,
                weights_only=False,
            )
            raw_map = ckpt['idx_to_sign']
            # Ensure keys are ints
            self.idx_to_sign = {
                int(k): v for k, v in raw_map.items()
            }
            print(f"  idx_to_sign loaded from checkpoint "
                  f"({len(self.idx_to_sign)} entries)")
        else:
            # v5: idx_to_sign from external JSON
            with open(SIGN_MAP_PATH) as f:
                sign_map = json.load(f)
            self.idx_to_sign = {v: k for k, v in sign_map.items()}

        # Subset filter (only for v5)
        self.use_subset = cfg['use_subset']
        if self.use_subset:
            with open(SIGN_MAP_PATH) as f:
                sign_map = json.load(f)
            self.subset_indices = sorted([
                sign_map[s] for s in CONVERSATIONAL_SUBSET
                if s in sign_map
            ])
            print(f"  Subset filter: {len(self.subset_indices)} signs")
        else:
            self.subset_indices = None
            print(f"  Subset filter: DISABLED (using all {cfg['n_classes']} classes)")

    def switch_model(self, key: str):
        """Hot-swap to a different model config."""
        if key == self._model_key:
            print(f"[WindowInference] Already using model '{key}'")
            return
        if key not in MODEL_CONFIGS:
            raise ValueError(f"Unknown model key: {key}. "
                             f"Available: {list(MODEL_CONFIGS.keys())}")
        self._load_for_key(key)

    @property
    def model_key(self) -> str:
        return self._model_key

    @torch.no_grad()
    def predict(self, window: np.ndarray):
        """
        Run inference on one window.

        Args:
            window: (64, 690) float32 — standardised

        Returns:
            sign_name:  str   — top-1 sign
            confidence: float — probability (within subset if active)
            top_k:      list  — [(sign_name, prob), ...] top-3
        """
        # (64, 690) → (1, 64, 690)
        x = torch.from_numpy(window).unsqueeze(0).to(self.device)

        logits = self.model(x)                      # (1, N)
        probs  = torch.softmax(logits, dim=1)[0]    # (N,)

        if self.use_subset and self.subset_indices:
            # Restrict to conversational subset
            subset_probs = probs[self.subset_indices]
            subset_probs = subset_probs / subset_probs.sum()  # renormalise

            k = min(DISPLAY_TOP_K, len(self.subset_indices))
            top_vals, top_local_idx = subset_probs.topk(k)

            top_k = [
                (
                    self.idx_to_sign[self.subset_indices[i.item()]],
                    v.item(),
                )
                for v, i in zip(top_vals, top_local_idx)
            ]
        else:
            # No subset filter — use all classes directly
            k = min(DISPLAY_TOP_K, probs.shape[0])
            top_vals, top_idx = probs.topk(k)

            top_k = [
                (
                    self.idx_to_sign.get(i.item(), f"class_{i.item()}"),
                    v.item(),
                )
                for v, i in zip(top_vals, top_idx)
            ]

        sign_name  = top_k[0][0]
        confidence = top_k[0][1]

        return sign_name, confidence, top_k


# ══════════════════════════════════════════════════════════════
# 3. STATE MACHINE
# ══════════════════════════════════════════════════════════════

class StateMachine:
    """
    Converts a raw stream of per-window predictions into a
    clean stream of emitted glosses.

    Rules:
        1. Confidence must exceed threshold
        2. Same sign must be predicted for MIN_STABLE_FRAMES
           consecutive windows before emission
        3. Cooldown period after emission prevents duplicates
    """

    def __init__(self):
        self._candidate      = None   # current sign being tracked
        self._stable_count   = 0      # consecutive windows with candidate
        self._cooldown       = 0      # frames until next emission allowed
        self._last_emitted   = None   # last emitted sign name

    def update(self, sign_name: str, confidence: float) -> Optional[str]:
        """
        Process one prediction.

        Args:
            sign_name:  predicted sign
            confidence: probability within subset

        Returns:
            emitted sign name if a gloss is emitted, else None
        """
        # Decrement cooldown
        if self._cooldown > 0:
            self._cooldown -= 1

        # Reject low-confidence predictions
        if confidence < CONFIDENCE_THRESHOLD:
            self._candidate    = None
            self._stable_count = 0
            return None

        # Track stability
        if sign_name == self._candidate:
            self._stable_count += 1
        else:
            self._candidate    = sign_name
            self._stable_count = 1

        # Emit if stable and not in cooldown
        if (
            self._stable_count >= MIN_STABLE_FRAMES
            and self._cooldown == 0
        ):
            self._cooldown     = COOLDOWN_FRAMES
            self._stable_count = 0
            self._last_emitted = sign_name
            return sign_name

        return None

    def reset(self):
        self._candidate    = None
        self._stable_count = 0
        self._cooldown     = 0
        self._last_emitted = None


# ══════════════════════════════════════════════════════════════
# 4. GLOSS ACCUMULATOR
# ══════════════════════════════════════════════════════════════

class GlossAccumulator:
    """
    Collects emitted glosses into a sentence buffer.
    Detects sentence boundary based on signing pause duration.
    """

    def __init__(self):
        self._buffer        = []
        self._last_add_time = None

    def add(self, gloss: str) -> None:
        """Add a new gloss to the buffer."""
        self._buffer.append(gloss.upper())
        self._last_add_time = time.time()

    def is_boundary(self) -> bool:
        """
        Return True if a sentence boundary is detected.
        Boundary = no new gloss for SENTENCE_PAUSE_SEC seconds
        AND buffer is not empty.
        """
        if not self._buffer:
            return False
        if self._last_add_time is None:
            return False
        elapsed = time.time() - self._last_add_time
        return elapsed >= SENTENCE_PAUSE_SEC

    def is_full(self) -> bool:
        """Return True if buffer has reached maximum capacity."""
        return len(self._buffer) >= MAX_GLOSS_BUFFER

    def flush(self):
        """
        Return the current gloss list and clear the buffer.

        Returns:
            glosses: list of str — e.g. ['HELLO', 'HUNGRY', 'WATER']
        """
        glosses = list(self._buffer)
        self._buffer        = []
        self._last_add_time = None
        return glosses

    def get_buffer(self):
        """Return current buffer without clearing."""
        return list(self._buffer)

    def reset(self):
        self._buffer        = []
        self._last_add_time = None


# ══════════════════════════════════════════════════════════════
# 5. TRANSLATOR
# ══════════════════════════════════════════════════════════════

class Translator:
    """
    Sends a gloss sequence to LM Studio for translation
    into natural English.

    Runs asynchronously so it never blocks the recognition loop.
    """

    def __init__(self, on_result_callback):
        """
        Args:
            on_result_callback: function(sentence: str) called
                                when translation is ready
        """
        self._callback = on_result_callback
        self._thread   = None

    def translate_async(self, glosses: list) -> None:
        """
        Start a background thread to translate glosses.

        Args:
            glosses: list of str, e.g. ['HELLO', 'HUNGRY', 'WATER']
        """
        if not glosses:
            return

        # Only one translation at a time
        if self._thread and self._thread.is_alive():
            return

        self._thread = threading.Thread(
            target=self._translate,
            args=(glosses,),
            daemon=True,
        )
        self._thread.start()

    def _translate(self, glosses: list) -> None:
        """
        Internal: call LM Studio API and invoke callback.
        """
        gloss_str = ' '.join(glosses)
        prompt    = TRANSLATION_PROMPT_TEMPLATE.format(glosses=gloss_str)

        payload = {
            "model": LM_STUDIO_MODEL,
            "messages": [
                {"role": "system", "content": TRANSLATION_SYSTEM_MESSAGE},
                {"role": "user",   "content": prompt},
            ],
            "temperature": LM_TEMPERATURE,
            "max_tokens":  LM_MAX_TOKENS,
        }

        try:
            response = requests.post(
                LM_STUDIO_URL,
                json=payload,
                timeout=15,
            )
            response.raise_for_status()
            data     = response.json()
            sentence = data['choices'][0]['message']['content'].strip()
            self._callback(sentence)

        except requests.exceptions.ConnectionError:
            # LM Studio not running — fall back to simple join
            sentence = ' '.join(w.capitalize() for w in glosses) + '.'
            self._callback(sentence)

        except Exception as e:
            print(f"[Translator] Error: {e}")
            sentence = ' '.join(w.capitalize() for w in glosses) + '.'
            self._callback(sentence)


# ══════════════════════════════════════════════════════════════
# 6. DISPLAY HELPERS
# ══════════════════════════════════════════════════════════════

def draw_overlay(
    frame: np.ndarray,
    top_k: list,
    gloss_buffer: list,
    translated_sentence: str,
    is_translating: bool,
) -> np.ndarray:
    """
    Draw the inference overlay on the camera frame.

    Layout:
        Top-left:    top-K predictions with confidence bars
        Bottom-left: accumulated gloss buffer
        Bottom:      translated English sentence
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Semi-transparent dark background for text areas
    panel_top = np.zeros((160, w, 3), dtype=np.uint8)
    panel_top[:] = (20, 20, 20)
    frame[:160] = cv2.addWeighted(frame[:160], 0.3, panel_top, 0.7, 0)

    panel_bot = np.zeros((100, w, 3), dtype=np.uint8)
    panel_bot[:] = (20, 20, 20)
    frame[h-100:] = cv2.addWeighted(frame[h-100:], 0.3, panel_bot, 0.7, 0)

    # ── Top predictions ────────────────────────────────────
    font       = cv2.FONT_HERSHEY_SIMPLEX
    bar_colors = [(0, 200, 100), (0, 150, 220), (200, 150, 0)]

    for i, (sign, prob) in enumerate(top_k):
        y_text = 30 + i * 45
        color  = bar_colors[i] if i < len(bar_colors) else (180, 180, 180)

        # Confidence bar
        bar_w = int(prob * (w // 3))
        cv2.rectangle(frame, (10, y_text - 18), (10 + bar_w, y_text - 5), color, -1)

        # Sign name and probability
        label = f"{sign:<15}  {prob*100:5.1f}%"
        cv2.putText(frame, label, (10, y_text),
                    font, 0.65, color, 2, cv2.LINE_AA)

    # ── Gloss buffer ───────────────────────────────────────
    if gloss_buffer:
        buffer_text = '  ·  '.join(gloss_buffer)
        cv2.putText(frame, buffer_text, (10, h - 65),
                    font, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    # ── Translated sentence ────────────────────────────────
    if is_translating:
        cv2.putText(frame, "Translating...", (10, h - 30),
                    font, 0.65, (100, 200, 255), 2, cv2.LINE_AA)
    elif translated_sentence:
        # Truncate if too long for one line
        max_chars = w // 12
        display   = translated_sentence[:max_chars]
        if len(translated_sentence) > max_chars:
            display += '...'
        cv2.putText(frame, display, (10, h - 30),
                    font, 0.65, (100, 255, 150), 2, cv2.LINE_AA)

    return frame


# ══════════════════════════════════════════════════════════════
# 7. MAIN INFERENCE LOOP
# ══════════════════════════════════════════════════════════════

def run_inference(camera_source=CAMERA_SOURCE):
    """
    Main real-time inference loop.

    Args:
        camera_source: int (webcam index) or str (URL / file path)
    """
    device = torch.device('cuda')

    print("=== ASL Inference Pipeline ===")
    print()

    # ── Load components ────────────────────────────────────
    print("Loading model...")
    inferencer = WindowInference(device)
    print("Model ready.")

    print("Loading preprocessor...")
    preprocessor = Preprocessor(MEAN_PATH, STD_PATH)
    print("Preprocessor ready.")

    state_machine = StateMachine()
    accumulator   = GlossAccumulator()

    # Shared state between main thread and translator callback
    translated_sentence = ['']
    is_translating      = [False]

    def on_translation(sentence: str):
        translated_sentence[0] = sentence
        is_translating[0]      = False
        print(f"\n[Translation] {sentence}\n")

    translator = Translator(on_result_callback=on_translation)

    # ── Open camera ────────────────────────────────────────
    # ── Camera setup ───────────────────────────────────────
    # Detect if source is an IP Webcam HTTP stream
    # If so, use snapshot polling instead of VideoCapture
    # This is more reliable in WSL2 with MJPEG streams
    use_snapshot = (
        isinstance(camera_source, str)
        and camera_source.startswith('http')
    )

    if use_snapshot:
        # Build snapshot URL from video URL
        # http://IP:PORT/video → http://IP:PORT/shot.jpg
        snapshot_url = camera_source.replace('/video', '/shot.jpg')
        print(f"Using snapshot mode: {snapshot_url}")
        cap = None

        # Verify snapshot is reachable
        try:
            resp = requests.get(snapshot_url, timeout=5)
            resp.raise_for_status()
            print("Snapshot endpoint verified.")
        except Exception as e:
            raise RuntimeError(
                f"Cannot reach snapshot URL: {snapshot_url}\n"
                f"Error: {e}"
            )
    else:
        snapshot_url = None
        print(f"Opening camera: {camera_source}")
        cap = cv2.VideoCapture(camera_source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS,          30)

        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera: {camera_source}\n"
                f"Options:\n"
                f"  Phone IP camera: "
                f"set CAMERA_SOURCE = 'http://IP:PORT/video'\n"
                f"  Video file:      "
                f"set CAMERA_SOURCE = 'path/to/file.mp4'\n"
                f"  Local webcam:    set CAMERA_SOURCE = 0"
            )
        print("Camera ready.")

    print()
    print("Controls:")
    print("  Q or ESC — quit")
    print("  R        — reset buffer and state machine")
    print("  SPACE    — force translation of current buffer")
    print()


    frame_count  = 0
    top_k        = [('...', 0.0)]

    with MpHolistic(
        static_image_mode        = False,
        model_complexity         = 1,
        smooth_landmarks         = True,
        enable_segmentation      = False,
        refine_face_landmarks    = False,
        min_detection_confidence = 0.5,
        min_tracking_confidence  = 0.5,
    ) as holistic:

        while True:
            # ── Read frame ─────────────────────────────────
            if use_snapshot:
                try:
                    resp = requests.get(snapshot_url, timeout=2)
                    img_array = np.frombuffer(resp.content, dtype=np.uint8)
                    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                    if frame is None:
                        continue
                except Exception:
                    continue
            else:
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    cap.grab()
                    continue

            # ── MediaPipe processing ───────────────────────
            # MediaPipe expects RGB
            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            rgb.flags.writeable = True

            # ── Preprocessing ──────────────────────────────
            preprocessor.update(results)
            frame_count += 1

            # ── Inference (every STRIDE frames) ───────────
            if frame_count % STRIDE_FRAMES == 0:
                window = preprocessor.get_window()
                sign_name, confidence, top_k = inferencer.predict(window)

                # ── State machine ──────────────────────────
                emitted = state_machine.update(sign_name, confidence)

                if emitted:
                    print(f"[Gloss] {emitted}  ({confidence*100:.1f}%)")
                    accumulator.add(emitted)

            # ── Sentence boundary / forced translation ─────
            should_translate = (
                accumulator.is_boundary() or
                accumulator.is_full()
            )

            if should_translate and not is_translating[0]:
                glosses = accumulator.flush()
                if glosses:
                    is_translating[0] = True
                    print(f"[Sentence] {' '.join(glosses)}")
                    translator.translate_async(glosses)

            # ── Draw landmarks ─────────────────────────────
            mp_drawing.draw_landmarks(
                frame,
                results.face_landmarks,
                FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=(80, 80, 80), thickness=1),
            )
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 200, 255), thickness=2),
                mp_drawing.DrawingSpec(color=(0, 200, 255), thickness=2),
            )
            mp_drawing.draw_landmarks(
                frame,
                results.left_hand_landmarks,
                HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 100), thickness=2),
                mp_drawing.DrawingSpec(color=(0, 255, 100), thickness=2),
            )
            mp_drawing.draw_landmarks(
                frame,
                results.right_hand_landmarks,
                HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(255, 100, 0), thickness=2),
                mp_drawing.DrawingSpec(color=(255, 100, 0), thickness=2),
            )

            # ── Overlay ────────────────────────────────────
            frame = draw_overlay(
                frame,
                top_k,
                accumulator.get_buffer(),
                translated_sentence[0],
                is_translating[0],
            )

            # ── Display ────────────────────────────────────
            cv2.imshow('ASL Inference — Press Q to quit', frame)

            # ── Key handling ───────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):          # Q or ESC
                break

            elif key == ord('r'):              # R — reset
                preprocessor.reset()
                state_machine.reset()
                accumulator.reset()
                translated_sentence[0] = ''
                is_translating[0]      = False
                print("[Reset]")

            elif key == ord(' '):              # SPACE — force translate
                glosses = accumulator.flush()
                if glosses:
                    is_translating[0] = True
                    print(f"[Forced] {' '.join(glosses)}")
                    translator.translate_async(glosses)

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    print("Inference stopped.")


# ══════════════════════════════════════════════════════════════
# Entry point
# python -m src.inference
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    run_inference()