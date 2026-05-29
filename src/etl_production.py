import numpy as np
import pandas as pd
import polars as pl
from pathlib import Path
from joblib import Parallel, delayed
from tqdm import tqdm
import json

import os
os.environ["POLARS_MAX_THREADS"] = "1" # Prevents polars from fighting joblib for CPU

# ── CONFIGURATION ──────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / 'data' / 'asl-signs'
OUTPUT_DIR = PROJECT_ROOT / 'data' / 'processed_v5'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

T_MAX = 64
N_LANDMARKS          = 115
N_POSITION_FEATURES  = N_LANDMARKS * 3   # 345
N_VELOCITY_FEATURES  = N_LANDMARKS * 3   # 345
N_FEATURES           = N_POSITION_FEATURES + N_VELOCITY_FEATURES  # 690

# Split signers (from notebook 01)
TEST_SIGNERS = [18796, 30680, 27610]
VAL_SIGNERS = [25571, 53618]

# ── LANDMARK SELECTION ─────────────────────────────────────
FACE_LANDMARKS = [107, 105, 66, 63, 70, 336, 334, 293, 296, 300, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380, 61, 40, 0, 267, 291, 146, 17, 375, 78, 82, 13, 312, 308, 14, 1, 2, 98, 327]
POSE_LANDMARKS = list(range(33))
LEFT_HAND_LANDMARKS = list(range(21))
RIGHT_HAND_LANDMARKS = list(range(21))

LANDMARK_SPEC = []
for idx in FACE_LANDMARKS: LANDMARK_SPEC.append(('face', idx))
for idx in POSE_LANDMARKS: LANDMARK_SPEC.append(('pose', idx))
for idx in LEFT_HAND_LANDMARKS: LANDMARK_SPEC.append(('left_hand', idx))
for idx in RIGHT_HAND_LANDMARKS: LANDMARK_SPEC.append(('right_hand', idx))

LANDMARK_LOOKUP = {(t, i): pos for pos, (t, i) in enumerate(LANDMARK_SPEC)}
IDX_LEFT_SHOULDER = 40 + 11
IDX_RIGHT_SHOULDER = 40 + 12

# ── THE PIPELINE FUNCTION (Validated) ──────────────────────
def process_one_file(file_path):
    try:
        df = pl.read_parquet(file_path, columns=['frame', 'type', 'landmark_index', 'x', 'y', 'z'])
        frames_sorted = sorted(df['frame'].unique().to_list())
        n_frames = len(frames_sorted)
        frame_to_idx = {f: i for i, f in enumerate(frames_sorted)}
        
        arr = np.full((n_frames, N_LANDMARKS, 3), np.nan, dtype=np.float32)
        
        # Fast extraction
        f_np, t_list, l_np = df['frame'].to_numpy(), df['type'].to_list(), df['landmark_index'].to_numpy()
        x_np, y_np, z_np = df['x'].to_numpy(), df['y'].to_numpy(), df['z'].to_numpy()
        
        for i in range(len(f_np)):
            key = (t_list[i], int(l_np[i]))
            if key in LANDMARK_LOOKUP:
                arr[frame_to_idx[int(f_np[i])], LANDMARK_LOOKUP[key]] = [x_np[i], y_np[i], z_np[i]]

        # Impute
  # NEW (explicit keyword arguments)
        arr_flat = pd.DataFrame(arr.reshape(n_frames, N_POSITION_FEATURES)).ffill(axis=0).bfill(axis=0).fillna(0.0).values.astype(np.float32)
        arr = arr_flat.reshape(n_frames, N_LANDMARKS, 3)

        # Normalize
        l_sh, r_sh = arr[:, IDX_LEFT_SHOULDER], arr[:, IDX_RIGHT_SHOULDER]
        anchor = (l_sh + r_sh) / 2.0
        scale = np.linalg.norm(l_sh - r_sh, axis=1, keepdims=True)
        scale = np.where(scale < 1e-5, 1.0, scale)
        arr = (arr - anchor[:, np.newaxis, :]) / scale[:, np.newaxis, :]

        # ── Step 4: Position flat vector ──────────────────
        # Grouped layout: [x_0...x_114 | y_0...y_114 | z_0...z_114]
        # Shape: (F, 345)
        pos_flat = np.concatenate(
            [arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]],
            axis=1
        ).astype(np.float32)

        # ── Step 4b: Velocity features ─────────────────────
        # vel[t] = pos[t] - pos[t-1]
        # vel[0] = 0.0 (no predecessor for first frame)
        # Computed BEFORE pad/crop so alignment is correct.
        # If computed after, padding zeros would create fake
        # velocity spikes at the sign boundaries.
        # Shape: (F, 345)
        vel_flat = np.zeros_like(pos_flat, dtype=np.float32)
        if n_frames > 1:
            vel_flat[1:] = pos_flat[1:] - pos_flat[:-1]

        # ── Step 5: Pad/Crop — identical indices for both ──
        if n_frames < T_MAX:
            pad_start = (T_MAX - n_frames) // 2

            pos_result = np.zeros(
                (T_MAX, N_POSITION_FEATURES), dtype=np.float32)
            vel_result = np.zeros(
                (T_MAX, N_VELOCITY_FEATURES), dtype=np.float32)

            pos_result[pad_start : pad_start + n_frames] = pos_flat
            vel_result[pad_start : pad_start + n_frames] = vel_flat

        else:
            crop_start = (n_frames - T_MAX) // 2
            pos_result = pos_flat[crop_start : crop_start + T_MAX]
            vel_result = vel_flat[crop_start : crop_start + T_MAX]

        # ── Concatenate [Position | Velocity] → (T_MAX, 690) ─
        res = np.concatenate(
            [pos_result, vel_result], axis=1
        ).astype(np.float32)

        return res
    except Exception as e:
        print(f"ERROR: {file_path} — {e}")
        return None

# ── MAIN EXECUTION ──────────────────────────────────────────
if __name__ == "__main__":
    train_csv = pd.read_csv(DATA_ROOT / 'train.csv')
    with open(DATA_ROOT / 'sign_to_prediction_index_map.json') as f:
        sign_map = json.load(f)

    for split in ['test', 'val', 'train']:
        if split == 'test': mask = train_csv['participant_id'].isin(TEST_SIGNERS)
        elif split == 'val': mask = train_csv['participant_id'].isin(VAL_SIGNERS)
        else: mask = ~train_csv['participant_id'].isin(TEST_SIGNERS + VAL_SIGNERS)
        
        df_split = train_csv[mask]
        paths = [str(DATA_ROOT / p) for p in df_split['path']]
        labels = [sign_map[s] for s in df_split['sign']]
        
        print(f"Processing {split} split ({len(paths)} files)...")
        X = Parallel(n_jobs=8)(delayed(process_one_file)(p) for p in tqdm(paths))
        
        # Filter failures
        valid = [i for i, x in enumerate(X) if x is not None]
        X = np.stack([X[i] for i in valid]).astype(np.float32)
        y = np.array([labels[i] for i in valid]).astype(np.int64)
        
        np.save(OUTPUT_DIR / f'X_{split}.npy', X)
        np.save(OUTPUT_DIR / f'y_{split}.npy', y)
        print(f"Saved {split}: X={X.shape}, y={y.shape}")