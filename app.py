# ══════════════════════════════════════════════════════════════
# app.py
# ASL Translation System — Flask Web Interface
#
# Run:  python app.py
# Open: http://localhost:5000
#
# Architecture:
#   Background thread: camera → MediaPipe → model → state machine
#   Flask routes:      video stream + JSON state + SocketIO events
#   Browser:           live feed + predictions + conversation
# ══════════════════════════════════════════════════════════════

import os
import time
import json
import threading
import requests
import queue
import numpy as np
import cv2
from pathlib import Path

os.environ['HSA_OVERRIDE_GFX_VERSION'] = '11.0.0'
os.environ['OPENCV_LOG_LEVEL']         = 'ERROR'
os.environ['QT_LOGGING_RULES']         = '*.debug=false;qt.qpa.*=false'

from flask import Flask, Response, render_template, jsonify, request
from flask_socketio import SocketIO
from src.inference import Preprocessor

import mediapipe as mp
mp_holistic    = mp.solutions.holistic
mp_drawing     = mp.solutions.drawing_utils
MpHolistic     = mp_holistic.Holistic
FACEMESH_CONTOURS = mp_holistic.FACEMESH_CONTOURS
POSE_CONNECTIONS  = mp_holistic.POSE_CONNECTIONS
HAND_CONNECTIONS  = mp_holistic.HAND_CONNECTIONS

import torch

from src.inference import (
    Preprocessor,
    WindowInference,
    GlossAccumulator,
    Translator,
)
from src.config import (
    MEAN_PATH, STD_PATH,
    STRIDE_FRAMES,
    CAMERA_SOURCE,
    CONFIDENCE_THRESHOLD,
    COOLDOWN_FRAMES,
    MIN_STABLE_FRAMES,
    SENTENCE_PAUSE_SEC,
    MAX_GLOSS_BUFFER,
    DISPLAY_TOP_K,
    TTS_BACKEND,
    TTS_ENABLED,
    TTS_RATE,
    TTS_VOLUME,
    MODEL_CONFIGS,
    ACTIVE_MODEL,
)


# ══════════════════════════════════════════════════════════════
# IMPROVED STATE MACHINE WITH IDLE DETECTION
# ══════════════════════════════════════════════════════════════

class ImprovedStateMachine:
    """
    Simplified State Machine for Laptop Testing.
    Uses Confidence as the primary trigger instead of hand velocity.
    """
    def __init__(self):
        self._candidate       = None
        self._stable_count    = 0
        self._cooldown        = 0
        self._threshold       = 0.05 # Dummy threshold for display

    @property
    def threshold(self): return self._threshold

    @property
    def is_calibrating(self): return False # Disable calibration for now

    def compute_hand_motion(self, feature_vector: np.ndarray) -> float:
        # Keep this for the UI motion bar, but don't use it to block inference
        hand_vel_indices = list(range(418, 460)) + list(range(533, 575)) + list(range(648, 690))
        hand_vel = feature_vector[hand_vel_indices]
        return float(np.abs(hand_vel).mean())

    def update(self, sign_name: str, confidence: float, hand_motion: float):
        result = {
            'state':      'ACTIVE', # Always active for testing
            'emitted':    None,
            'sign_name':  sign_name,
            'confidence': confidence,
        }

        if self._cooldown > 0:
            self._cooldown -= 1
            return result

        if confidence < CONFIDENCE_THRESHOLD:
            self._candidate = None
            self._stable_count = 0
            return result

        if sign_name == self._candidate:
            self._stable_count += 1
        else:
            self._candidate = sign_name
            self._stable_count = 1

        if self._stable_count >= MIN_STABLE_FRAMES and self._cooldown == 0:
            self._cooldown = COOLDOWN_FRAMES
            self._stable_count = 0
            result['emitted'] = sign_name

        return result

    def reset(self):
        self._candidate = None
        self._stable_count = 0
        self._cooldown = 0

# ══════════════════════════════════════════════════════════════
# THREADED CAMERA CAPTURE
# ══════════════════════════════════════════════════════════════

class CameraThread:
    """
    Dedicated thread for camera frame capture.

    Decouples camera I/O from the inference loop so that
    HTTP latency (IP camera) or USB latency (local webcam)
    never blocks MediaPipe or the model.

    For IP cameras: uses requests.Session() for persistent
    HTTP connections and ?quality=30 for smaller JPEGs.

    Frames are stored in a bounded queue (maxsize=2) so
    the inference thread always gets the most recent frame
    without memory buildup.
    """

    def __init__(self, source):
        self._source = source
        self._queue = queue.Queue(maxsize=2)
        self._running = False
        self._thread = None

        # Detect IP camera vs local webcam
        self._use_snapshot = (
            isinstance(source, str) and source.startswith('http')
        )

        if self._use_snapshot:
            self._snapshot_url = source.replace('/video', '/shot.jpg')
            # Append quality parameter for smaller JPEG payloads
            if '?' not in self._snapshot_url:
                self._snapshot_url += '?quality=30'
            else:
                self._snapshot_url += '&quality=30'
            # Persistent HTTP connection — avoids TCP handshake per frame
            self._session = requests.Session()
            self._cap = None
            print(f"[Camera] Snapshot mode: {self._snapshot_url}")
        else:
            self._snapshot_url = None
            self._session = None
            self._cap = cv2.VideoCapture(source)
            if not self._cap.isOpened():
                raise RuntimeError(f"Cannot open camera: {source}")
            print(f"[Camera] Local camera: {source}")

    def start(self):
        """Start the background frame-grabbing thread."""
        self._running = True
        self._thread = threading.Thread(
            target=self._grab_loop, daemon=True
        )
        self._thread.start()

    def stop(self):
        """Stop the thread and release resources."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap is not None:
            self._cap.release()
        if self._session is not None:
            self._session.close()

    def get_frame(self):
        """
        Get the latest frame. Returns None if no frame available.
        Non-blocking with a short timeout.
        """
        try:
            return self._queue.get(timeout=0.05)
        except queue.Empty:
            return None

    def _grab_loop(self):
        """Continuously grab frames in background."""
        while self._running:
            frame = self._grab_one()
            if frame is None:
                time.sleep(0.01)
                continue

            # Resize immediately to 640x480 — never pass full 1080p downstream
            frame = cv2.resize(frame, (640, 480))

            # Drop oldest frame if queue is full (keep latency low)
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass

            self._queue.put(frame)

    def _grab_one(self):
        """Grab a single frame from the camera source."""
        if self._use_snapshot:
            try:
                resp = self._session.get(
                    self._snapshot_url, timeout=2
                )
                img_array = np.frombuffer(resp.content, dtype=np.uint8)
                frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                return frame
            except requests.exceptions.ConnectionError:
                print("[Camera] Connection lost — reconnecting...")
                self._session = requests.Session()
                return None
            except Exception:
                return None
        else:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                self._cap.grab()
                return None
            return frame


# ══════════════════════════════════════════════════════════════
# TEXT-TO-SPEECH
# ══════════════════════════════════════════════════════════════

_tts_lock = threading.Lock()
_tts_engine = None

def _init_tts():
    """Initialize the TTS engine based on config."""
    global _tts_engine

    if TTS_BACKEND == 'espeak':
        try:
            import pyttsx3
            _tts_engine = pyttsx3.init(driverName='espeak')
            _tts_engine.setProperty('rate', TTS_RATE)
            _tts_engine.setProperty('volume', TTS_VOLUME)
            print(f"[TTS] espeak backend initialized (rate={TTS_RATE})")
        except Exception as e:
            print(f"[TTS] espeak init failed: {e}")
            print("[TTS] Install: sudo apt install espeak && pip install pyttsx3")
            _tts_engine = None

    elif TTS_BACKEND == 'gtts':
        # gTTS doesn't need pre-initialization
        _tts_engine = 'gtts'
        print("[TTS] gTTS backend selected")

    else:
        print(f"[TTS] Unknown backend: {TTS_BACKEND}")
        _tts_engine = None


def speak(text: str):
    """
    Speak text in a background thread — never blocks inference.

    Uses espeak (pyttsx3) or gTTS + mpg123 depending on config.
    Thread-safe: serialized via _tts_lock.
    """
    if not TTS_ENABLED or _tts_engine is None:
        return

    def _speak_espeak():
        with _tts_lock:
            try:
                _tts_engine.say(text)
                _tts_engine.runAndWait()
            except Exception as e:
                print(f"[TTS] espeak error: {e}")

    def _speak_gtts():
        try:
            import subprocess
            import tempfile
            from gtts import gTTS

            tts = gTTS(text=text, lang='en')
            with tempfile.NamedTemporaryFile(
                suffix='.mp3', delete=False
            ) as f:
                tmp_path = f.name
                tts.save(tmp_path)

            # Play with mpg123 (quiet mode)
            subprocess.run(
                ['mpg123', '-q', tmp_path],
                timeout=30,
                capture_output=True,
            )
            os.unlink(tmp_path)
        except Exception as e:
            print(f"[TTS] gTTS error: {e}")
            print("[TTS] Install: pip install gtts && sudo apt install mpg123")

    if TTS_BACKEND == 'espeak':
        target = _speak_espeak
    else:
        target = _speak_gtts

    threading.Thread(target=target, daemon=True).start()


# Initialize TTS at import time
_init_tts()


# ══════════════════════════════════════════════════════════════
# FLASK + SOCKETIO SETUP
# ══════════════════════════════════════════════════════════════

app = Flask(__name__)
app.config['SECRET_KEY'] = 'asl-translation-2025'
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='threading')

# ── Shared state (thread-safe) ─────────────────────────────
state_lock = threading.Lock()
shared = {
    'frame':          None,
    'top_k':          [],
    'gloss_buffer':   [],
    'translated':     '',
    'is_translating': False,
    'conversation':   [],
    'frame_count':    0,
    'fps':            0.0,
    'state':          'CALIBRATING',
    'hand_motion':    0.0,
    'threshold':      0.12,
    'is_calibrating': True,
    'tts_enabled':    TTS_ENABLED,
    'model_key':      ACTIVE_MODEL,
    'model_name':     MODEL_CONFIGS[ACTIVE_MODEL]['name'],
    'switch_pending': None,       # set by /switch_model, consumed by loop
    # Debug timing (ms)
    'debug': {
        'mediapipe_ms':  0.0,
        'preprocess_ms': 0.0,
        'model_ms':      0.0,
        'loop_ms':       0.0,
        'buffer_fill':   0,
        'frame_count':   0,
        'stride':        STRIDE_FRAMES,
    },
    # ── Recorder state ─────────────────────────────────────
    'record_target':  None,   # sign name being recorded, None = not recording
    'record_buffer':  [],     # accumulates raw (115,3) landmark arrays
}


# ══════════════════════════════════════════════════════════════
# BACKGROUND INFERENCE THREAD
# ══════════════════════════════════════════════════════════════

def inference_loop():
    """
    Runs continuously in a background thread.
    Captures frames → MediaPipe → model → state machine → display.
    """
    device = torch.device('cuda')

    # ── Load components ────────────────────────────────────
    print("[Worker] Loading model...")
    inferencer   = WindowInference(device)
    preprocessor = Preprocessor(MEAN_PATH, STD_PATH)
    state_machine = ImprovedStateMachine()
    accumulator   = GlossAccumulator()

    def on_translation(sentence: str):
        with state_lock:
            shared['translated']     = sentence
            shared['is_translating'] = False
            shared['conversation'].append({
                'role':    'deaf',
                'content': sentence,
                'time':    time.strftime('%H:%M:%S'),
            })
        socketio.emit('translation', {'sentence': sentence})
        print(f"[Translation] {sentence}")

        # Speak the translation aloud (non-blocking)
        if shared.get('tts_enabled', True):
            speak(sentence)

    translator = Translator(on_result_callback=on_translation)

    # ── Camera setup (threaded) ────────────────────────────
    camera = CameraThread(CAMERA_SOURCE)
    camera.start()

    print("[Worker] Starting inference loop...")

    frame_count = 0
    fps_counter = 0
    fps_timer   = time.time()
    top_k       = [('...', 0.0)]
    current_state = 'IDLE'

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
            # ── Check for model switch request ─────────────
            with state_lock:
                pending = shared.get('switch_pending')
            if pending is not None:
                try:
                    print(f"[Worker] Switching model to '{pending}'...")
                    inferencer.switch_model(pending)
                    state_machine.reset()
                    accumulator = GlossAccumulator()
                    with state_lock:
                        shared['model_key']      = pending
                        shared['model_name']     = MODEL_CONFIGS[pending]['name']
                        shared['switch_pending'] = None
                        shared['gloss_buffer']   = []
                        shared['translated']     = ''
                    socketio.emit('model_switched', {
                        'model_key':  pending,
                        'model_name': MODEL_CONFIGS[pending]['name'],
                    })
                    print(f"[Worker] Model switched to '{pending}' successfully")
                except Exception as e:
                    print(f"[Worker] Model switch failed: {e}")
                    with state_lock:
                        shared['switch_pending'] = None

            # ── Capture frame (from camera thread) ─────────
            frame = camera.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            h, w = frame.shape[:2]

            # ── MediaPipe ──────────────────────────────────
            t_mp = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            rgb.flags.writeable = True
            dt_mp = (time.perf_counter() - t_mp) * 1000

            # ── Preprocessing ──────────────────────────────
            t_pre = time.perf_counter()
            preprocessor.update(results)
            # ── Recorder: collect raw landmarks if active ──
            with state_lock:
                if shared['record_target'] is not None:
                    raw_lms = preprocessor._extract_raw(results)
                    shared['record_buffer'].append(raw_lms.tolist())
                    if len(shared['record_buffer']) >= 64:
                        target   = shared['record_target']
                        save_dir = Path(f"data/personal_raw/{target}")
                        save_dir.mkdir(parents=True, exist_ok=True)
                        fname    = f"sample_{int(time.time())}.npy"
                        np.save(
                            save_dir / fname,
                            np.array(shared['record_buffer'],
                                     dtype=np.float32)
                        )
                        print(f"[Recorder] Saved {target}/{fname}")
                        shared['record_target'] = None
                        shared['record_buffer'] = []
                        socketio.emit('sample_saved', {
                            'sign': target,
                            'file': fname,
                        })
            frame_count += 1
            fps_counter += 1

            # ── Get latest raw feature vector for motion ───
            latest_raw = preprocessor._buffer[-1]
            hand_motion = state_machine.compute_hand_motion(latest_raw)
            dt_pre = (time.perf_counter() - t_pre) * 1000

            # ── Inference every STRIDE frames ──────────────
            dt_model = 0.0
            if frame_count % STRIDE_FRAMES == 0:
                t_model = time.perf_counter()
                window = preprocessor.get_window()
                sign_name, confidence, top_k = inferencer.predict(window)
                dt_model = (time.perf_counter() - t_model) * 1000

                sm_result = state_machine.update(
                    sign_name, confidence, hand_motion
                )
                current_state = sm_result['state']

                if sm_result['emitted']:
                    emitted = sm_result['emitted']
                    print(f"[Gloss] {emitted} "
                          f"({confidence*100:.1f}% | "
                          f"motion={hand_motion:.3f})")
                    accumulator.add(emitted)
                    socketio.emit('gloss', {
                        'sign':       emitted,
                        'confidence': round(confidence * 100, 1),
                        'buffer':     accumulator.get_buffer(),
                    })

            # ── Sentence boundary ──────────────────────────
            should_translate = (
                accumulator.is_boundary() or
                accumulator.is_full()
            )
            if should_translate and not shared['is_translating']:
                glosses = accumulator.flush()
                if glosses:
                    with state_lock:
                        shared['is_translating'] = True
                        shared['gloss_buffer']   = []
                    print(f"[Sentence] {' '.join(glosses)}")
                    translator.translate_async(glosses)

            # ── Loop timing & FPS ──────────────────────────
            dt_loop = (time.perf_counter() - t_mp) * 1000  # total since mediapipe start
            now = time.time()
            if now - fps_timer >= 1.0:
                fps         = fps_counter / (now - fps_timer)
                fps_counter = 0
                fps_timer   = now
                with state_lock:
                    shared['fps'] = round(fps, 1)

            # ── Update debug metrics ───────────────────────
            with state_lock:
                shared['debug'].update({
                    'mediapipe_ms':  round(dt_mp, 1),
                    'preprocess_ms': round(dt_pre, 1),
                    'model_ms':      round(dt_model, 1),
                    'loop_ms':       round(dt_loop, 1),
                    'buffer_fill':   len(preprocessor._buffer),
                    'frame_count':   frame_count,
                })

            # ── Draw landmarks ─────────────────────────────
            if results.face_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.face_landmarks,
                    FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=(60, 60, 60), thickness=1),
                )
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(
                        color=(0, 200, 255), thickness=2),
                    mp_drawing.DrawingSpec(
                        color=(0, 200, 255), thickness=2),
                )
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.left_hand_landmarks,
                    HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(
                        color=(0, 255, 100), thickness=2),
                    mp_drawing.DrawingSpec(
                        color=(0, 255, 100), thickness=2),
                )
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.right_hand_landmarks,
                    HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(
                        color=(255, 100, 0), thickness=2),
                    mp_drawing.DrawingSpec(
                        color=(255, 100, 0), thickness=2),
                )

            # ── Draw overlay ───────────────────────────────
            # Top panel background
            overlay_h = 170
            panel_top = np.zeros((overlay_h, w, 3), dtype=np.uint8)
            panel_top[:] = (20, 20, 20)
            frame[:overlay_h] = cv2.addWeighted(
                frame[:overlay_h], 0.3, panel_top, 0.7, 0
            )

            # Bottom panel background
            bot_h = 100
            panel_bot = np.zeros((bot_h, w, 3), dtype=np.uint8)
            panel_bot[:] = (20, 20, 20)
            frame[h - bot_h:] = cv2.addWeighted(
                frame[h - bot_h:], 0.3, panel_bot, 0.7, 0
            )

            font = cv2.FONT_HERSHEY_SIMPLEX

            # State indicator
            if current_state == 'CALIBRATING':
                state_color = (0, 170, 255)   # orange-ish
                state_text  = 'Calibrating... stay still'
            elif current_state == 'IDLE':
                state_color = (100, 100, 100)
                state_text  = 'Waiting for signs...'
            else:
                state_color = (0, 200, 100)
                state_text  = 'Signing detected'

            cv2.circle(frame, (20, 20), 6, state_color, -1)
            cv2.putText(frame, state_text, (35, 25),
                        font, 0.55, state_color, 1, cv2.LINE_AA)

            # Motion bar with threshold marker
            threshold = state_machine.threshold
            motion_bar_w = min(int(hand_motion * 800), w - 20)
            motion_color = (0, 200, 100) if current_state == 'ACTIVE' \
                          else (80, 80, 80)
            cv2.rectangle(frame,
                (10, overlay_h - 12),
                (10 + motion_bar_w, overlay_h - 6),
                motion_color, -1)

            # Threshold marker line on the motion bar
            thresh_x = min(int(threshold * 800), w - 20) + 10
            cv2.line(frame,
                (thresh_x, overlay_h - 14),
                (thresh_x, overlay_h - 4),
                (0, 0, 255), 2)  # red line at threshold

            cv2.putText(frame,
                f"motion: {hand_motion:.3f}  thr: {threshold:.3f}",
                (10, overlay_h - 16),
                font, 0.4, (120, 120, 120), 1, cv2.LINE_AA)

            # Top predictions (only show when ACTIVE)
            if current_state == 'ACTIVE':
                bar_colors = [
                    (0, 200, 100),
                    (0, 150, 220),
                    (200, 150, 0),
                ]
                for i, (sign, prob) in enumerate(top_k):
                    y_text = 55 + i * 35
                    color  = bar_colors[i % len(bar_colors)]
                    bar_w  = int(prob * (w // 3))
                    cv2.rectangle(frame,
                        (10, y_text - 14),
                        (10 + bar_w, y_text - 4),
                        color, -1)
                    label = f"{sign:<12} {prob*100:5.1f}%"
                    cv2.putText(frame, label, (10, y_text),
                                font, 0.55, color, 2, cv2.LINE_AA)

            # FPS
            cv2.putText(frame,
                f"FPS: {shared['fps']}",
                (w - 100, 25),
                font, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

            # Gloss buffer (bottom)
            gloss_buf = accumulator.get_buffer()
            if gloss_buf:
                buffer_text = '  ·  '.join(gloss_buf)
                cv2.putText(frame, buffer_text,
                    (10, h - 65),
                    font, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

            # Translation (bottom)
            with state_lock:
                trans = shared['translated']
                is_trans = shared['is_translating']

            if is_trans:
                cv2.putText(frame, "Translating...",
                    (10, h - 30),
                    font, 0.6, (100, 200, 255), 2, cv2.LINE_AA)
            elif trans:
                max_chars = w // 12
                display = trans[:max_chars]
                if len(trans) > max_chars:
                    display += '...'
                cv2.putText(frame, display,
                    (10, h - 30),
                    font, 0.6, (100, 255, 150), 2, cv2.LINE_AA)

            # ── Encode and store ───────────────────────────
            _, jpeg = cv2.imencode(
                '.jpg', frame,
                [cv2.IMWRITE_JPEG_QUALITY, 80],
            )

            with state_lock:
                shared['frame']       = jpeg.tobytes()
                shared['top_k']       = top_k if current_state == 'ACTIVE' \
                                        else [('Waiting...', 0.0)]
                shared['gloss_buffer'] = gloss_buf
                shared['frame_count'] = frame_count
                shared['state']       = current_state
                shared['hand_motion'] = round(hand_motion, 4)
                shared['threshold']   = round(state_machine.threshold, 4)
                shared['is_calibrating'] = state_machine.is_calibrating

    camera.stop()


# ══════════════════════════════════════════════════════════════
# FLASK ROUTES
# ══════════════════════════════════════════════════════════════

def generate_frames():
    """MJPEG stream generator for the browser."""
    while True:
        with state_lock:
            frame_bytes = shared['frame']

        if frame_bytes is None:
            time.sleep(0.05)
            continue

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame_bytes +
            b'\r\n'
        )
        time.sleep(0.033)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame',
    )


@app.route('/state')
def get_state():
    with state_lock:
        return jsonify({
            'top_k':          shared['top_k'],
            'gloss_buffer':   shared['gloss_buffer'],
            'translated':     shared['translated'],
            'is_translating': shared['is_translating'],
            'fps':            shared['fps'],
            'state':          shared['state'],
            'hand_motion':    shared['hand_motion'],
            'threshold':      shared['threshold'],
            'is_calibrating': shared['is_calibrating'],
            'tts_enabled':    shared['tts_enabled'],
            'model_key':      shared['model_key'],
            'model_name':     shared['model_name'],
            'debug':          shared['debug'],
        })


@app.route('/hearing_message', methods=['POST'])
def hearing_message():
    data    = request.get_json()
    message = data.get('message', '').strip()

    if message:
        with state_lock:
            shared['conversation'].append({
                'role':    'hearing',
                'content': message,
                'time':    time.strftime('%H:%M:%S'),
            })
        socketio.emit('hearing_message', {
            'message': message,
            'time':    time.strftime('%H:%M:%S'),
        })
        print(f"[Hearing] {message}")

    return jsonify({'status': 'ok'})


@app.route('/reset', methods=['POST'])
def reset():
    with state_lock:
        shared['gloss_buffer']   = []
        shared['translated']     = ''
        shared['is_translating'] = False
    socketio.emit('reset', {})
    return jsonify({'status': 'ok'})


@app.route('/toggle_tts', methods=['POST'])
def toggle_tts():
    with state_lock:
        shared['tts_enabled'] = not shared['tts_enabled']
        enabled = shared['tts_enabled']
    print(f"[TTS] {'Enabled' if enabled else 'Disabled'}")
    return jsonify({'tts_enabled': enabled})


@app.route('/switch_model', methods=['POST'])
def switch_model():
    data = request.get_json()
    key  = data.get('model_key', '').strip()

    if key not in MODEL_CONFIGS:
        return jsonify({
            'status': 'error',
            'message': f"Unknown model: {key}. Available: {list(MODEL_CONFIGS.keys())}",
        }), 400

    with state_lock:
        if shared['model_key'] == key:
            return jsonify({
                'status': 'ok',
                'model_key': key,
                'model_name': MODEL_CONFIGS[key]['name'],
                'message': f'Already using model {key}',
            })
        shared['switch_pending'] = key

    print(f"[Model] Switch requested: {key}")
    return jsonify({
        'status': 'ok',
        'model_key': key,
        'model_name': MODEL_CONFIGS[key]['name'],
        'message': f'Switching to {key}... will take a few seconds.',
    })


@app.route('/available_models')
def available_models():
    models = []
    for key, cfg in MODEL_CONFIGS.items():
        models.append({
            'key':  key,
            'name': cfg['name'],
            'n_classes': cfg['n_classes'],
            'use_subset': cfg['use_subset'],
        })
    with state_lock:
        active = shared['model_key']
    return jsonify({'models': models, 'active': active})

@app.route('/recorder')
def recorder_page():
    from src.config import CONVERSATIONAL_SUBSET
    # Count existing samples per sign
    sample_counts = {}
    for sign in CONVERSATIONAL_SUBSET:
        sign_dir = Path(f"data/personal_raw/{sign}")
        sample_counts[sign] = len(list(sign_dir.glob('*.npy'))) \
                              if sign_dir.exists() else 0
    return render_template(
        'recorder.html',
        signs=sorted(CONVERSATIONAL_SUBSET),
        sample_counts=sample_counts,
        target_samples=15,
    )


@app.route('/start_recording', methods=['POST'])
def start_recording():
    data = request.get_json()
    sign = data.get('sign', '').strip().lower()
    if not sign:
        return jsonify({'status': 'error', 'message': 'No sign specified'}), 400
    with state_lock:
        if shared['record_target'] is not None:
            return jsonify({'status': 'error', 'message': 'Already recording'}), 400
        shared['record_target'] = sign
        shared['record_buffer'] = []
    print(f"[Recorder] Started recording: {sign}")
    return jsonify({'status': 'ok', 'sign': sign})


@app.route('/recorder_status')
def recorder_status():
    with state_lock:
        target = shared['record_target']
        buf_len = len(shared['record_buffer'])
    # Count samples per sign
    from src.config import CONVERSATIONAL_SUBSET
    sample_counts = {}
    for sign in CONVERSATIONAL_SUBSET:
        sign_dir = Path(f"data/personal_raw/{sign}")
        sample_counts[sign] = len(list(sign_dir.glob('*.npy'))) \
                              if sign_dir.exists() else 0
    return jsonify({
        'is_recording': target is not None,
        'record_target': target,
        'frames_collected': buf_len,
        'frames_needed': 64,
        'progress': round(buf_len / 64 * 100),
        'sample_counts': sample_counts,
    })



# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    worker = threading.Thread(target=inference_loop, daemon=True)
    worker.start()

    print()
    print("=" * 50)
    print("  ASL Translation System")
    print("  Open in browser: http://localhost:5000")
    print("=" * 50)
    print()

    socketio.run(
        app,
        host='0.0.0.0',
        port=5000,
        debug=False,
        allow_unsafe_werkzeug=True,
    )