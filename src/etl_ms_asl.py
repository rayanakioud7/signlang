# ══════════════════════════════════════════════════════════════
# src/etl_ms_asl.py
# Automated MS-ASL Pipeline: YouTube -> Trim -> Landmarks -> NPY
# ══════════════════════════════════════════════════════════════

import os
import json
import subprocess
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from tqdm import tqdm
import threading
import time

# ── CONFIGURATION ──────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / 'data' / 'MS-ASL'
RAW_VIDEO_DIR = PROJECT_ROOT / 'data' / 'ms_asl_raw'
OUTPUT_DIR = PROJECT_ROOT / 'data' / 'processed_ms_asl'
RAW_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Landmarks Config (FROZEN)
T_MAX = 64
FACE_LANDMARK_INDICES = [107, 105, 66, 63, 70, 336, 334, 293, 296, 300, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380, 61, 40, 0, 267, 291, 146, 17, 375, 78, 82, 13, 312, 308, 14, 1, 2, 98, 327]

# Our 67 signs subset
CONVERSATIONAL_SUBSET = {'hello', 'bye', 'yes', 'no', 'please', 'thankyou', 'mom', 'dad', 'boy', 'girl', 'man', 'brother', 'uncle', 'aunt', 'grandma', 'bird', 'pig', 'cow', 'tiger', 'horse', 'elephant', 'lion', 'frog', 'zebra', 'wolf', 'drink', 'water', 'milk', 'apple', 'carrot', 'fish', 'cereal', 'go', 'jump', 'dance', 'find', 'look', 'read', 'talk', 'think', 'open', 'close', 'happy', 'sad', 'mad', 'cry', 'smile', 'sick', 'hungry', 'thirsty', 'clean', 'hot', 'wet', 'dry', 'loud', 'quiet', 'fast', 'cute', 'who', 'where', 'why', 'now', 'later', 'tomorrow', 'yesterday', 'morning', 'night'}

# ── MEDIAPIPE INITIALIZATION ──────────────────────────────
mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(static_image_mode=False, model_complexity=1)

# ── HELPER FUNCTIONS ───────────────────────────────────────

def get_video_url(raw_url):
    if "watch?v=" in raw_url: return raw_url
    if raw_url.startswith("www"): return "https://" + raw_url
    return raw_url

def extract_landmarks_from_video(video_path):
    """Processes video and returns (F, 115, 3) landmarks."""
    cap = cv2.VideoCapture(str(video_path))
    frame_landmarks = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(frame_rgb)
        
        # 115 Landmark Extraction (SAME AS PRODUCTION)
        arr = np.zeros((115, 3), dtype=np.float32)
        if results.face_landmarks:
            for i, idx in enumerate(FACE_LANDMARK_INDICES):
                lm = results.face_landmarks.landmark[idx]
                arr[i] = [lm.x, lm.y, lm.z]
        if results.pose_landmarks:
            for i in range(33):
                lm = results.pose_landmarks.landmark[i]
                arr[40+i] = [lm.x, lm.y, lm.z]
        if results.left_hand_landmarks:
            for i in range(21):
                lm = results.left_hand_landmarks.landmark[i]
                arr[73+i] = [lm.x, lm.y, lm.z]
        if results.right_hand_landmarks:
            for i in range(21):
                lm = results.right_hand_landmarks.landmark[i]
                arr[94+i] = [lm.x, lm.y, lm.z]
        
        frame_landmarks.append(arr)
    
    cap.release()
    return np.array(frame_landmarks) if frame_landmarks else None

def process_landmarks_to_v5(arr):
    """Normalize, Velocity, Pad/Crop -> (64, 690)"""
    n_frames = arr.shape[0]
    
    # 1. Normalize (Shoulder-relative)
    l_sh, r_sh = arr[:, 51], arr[:, 52] # 40+11, 40+12
    anchor = (l_sh + r_sh) / 2.0
    scale = np.linalg.norm(l_sh - r_sh, axis=1, keepdims=True)
    scale = np.where(scale < 1e-5, 1.0, scale)
    arr = (arr - anchor[:, np.newaxis, :]) / scale[:, np.newaxis, :]
    
    # 2. Flatten and Velocity
    pos_flat = np.concatenate([arr[:,:,0], arr[:,:,1], arr[:,:,2]], axis=1)
    vel_flat = np.zeros_like(pos_flat)
    if n_frames > 1: vel_flat[1:] = pos_flat[1:] - pos_flat[:-1]
    
    # 3. Pad/Crop
    if n_frames < T_MAX:
        res = np.zeros((T_MAX, 690), dtype=np.float32)
        start = (T_MAX - n_frames) // 2
        res[start:start+n_frames, :345] = pos_flat
        res[start:start+n_frames, 345:] = vel_flat
    else:
        start = (n_frames - T_MAX) // 2
        res = np.concatenate([pos_flat[start:start+T_MAX], vel_flat[start:start+T_MAX]], axis=1)
    
    return res

# ── MAIN PIPELINE ──────────────────────────────────────────

def process_entry(entry, idx):
    sign = entry['clean_text'].lower().strip()
    if sign not in CONVERSATIONAL_SUBSET: return None
    
    url = get_video_url(entry['url'])
    start_t, end_t = entry['start_time'], entry['end_time']
    video_filename = RAW_VIDEO_DIR / f"temp_{idx}.mp4"
    output_npy = OUTPUT_DIR / f"msasl_{idx}.npy"
    
    if output_npy.exists(): return str(output_npy)

    # 1. Download and Trim using ffmpeg + yt-dlp pipe (Fastest way)
    # This avoids downloading the whole 10min video
    cmd = [
        "yt-dlp", "-g", "-f", "bestvideo[height<=480][ext=mp4]", url
    ]
    try:
        direct_url = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode().strip()
        # Trim directly from the stream
        ffmpeg_cmd = [
            "ffmpeg", "-ss", str(start_t), "-to", str(end_t), 
            "-i", direct_url, "-c", "copy", "-y", str(video_filename)
        ]
        subprocess.run(ffmpeg_cmd, check=True, capture_output=True)
        
        # 2. Extract Landmarks
        raw_lms = extract_landmarks_from_video(video_filename)
        if raw_lms is not None:
            v5_features = process_landmarks_to_v5(raw_lms)
            np.save(output_npy, v5_features)
            
        # 3. Cleanup
        if video_filename.exists(): video_filename.unlink()
        return (v5_features, sign, entry['signer_id'])
    
    except Exception as e:
        if video_filename.exists(): video_filename.unlink()
        return None

# ── EXECUTION ──────────────────────────────────────────────

if __name__ == "__main__":
    all_entries = []
    for split in ['train', 'val', 'test']:
        with open(DATA_ROOT / f'MSASL_{split}.json') as f:
            all_entries.extend(json.load(f))
    
    print(f"Total MS-ASL entries: {len(all_entries)}")
    
    results_x = []
    results_y = []
    results_signers = []
    
    # We load our sign_map to keep indices consistent
    with open(PROJECT_ROOT / 'data/asl-signs/sign_to_prediction_index_map.json') as f:
        sign_map = json.load(f)

    # Note: We process sequentially to avoid getting banned by YouTube
    for i, entry in enumerate(tqdm(all_entries)):
        res = process_entry(entry, i)
        if res:
            feat, sign, s_id = res
            results_x.append(feat)
            results_y.append(sign_map[sign])
            results_signers.append(s_id)

    # Save final blocks
    if results_x:
        np.save(OUTPUT_DIR / "X_msasl_all.npy", np.array(results_x))
        np.save(OUTPUT_DIR / "y_msasl_all.npy", np.array(results_y))
        np.save(OUTPUT_DIR / "signers_msasl_all.npy", np.array(results_signers))
        print("Success! MS-ASL landmarks saved.")