# ══════════════════════════════════════════════════════════════
# src/etl_popsign.py
# Automated PopSign ETL Pipeline — Streaming + Resumable
#
# Strategy:
#   For each sign in 67-sign subset:
#     For each split (train, val, test):
#       1. Download .tar file
#       2. Stream videos from tar one at a time
#       3. Run MediaPipe → 115 landmarks → (64, 690)
#       4. Accumulate processed arrays
#       5. Delete .tar after processing
#     Save per-sign .npz checkpoint
#   Combine all sign checkpoints into final arrays
#
# Resumable:
#   Each sign saves a checkpoint .npz file.
#   If interrupted, re-running skips completed signs.
#
# Storage:
#   Peak usage: ~4 GB (one tar + temp extraction)
#   Final output: ~2-3 GB processed arrays
#
# Run:  python -m src.etl_popsign
# Time: ~18 hours (all 67 signs, all splits)
# ══════════════════════════════════════════════════════════════

import os
import gc
import sys
import json
import time
import shutil
import tarfile
import traceback
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from collections import defaultdict

import mediapipe as mp

# ── Paths ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
POPSIGN_RAW  = PROJECT_ROOT / 'data' / 'popsign_raw'
POPSIGN_TMP  = PROJECT_ROOT / 'data' / 'popsign_tmp'
CHECKPOINT_DIR = PROJECT_ROOT / 'data' / 'popsign_checkpoints'
OUTPUT_DIR   = PROJECT_ROOT / 'data' / 'processed_popsign'
SIGN_MAP_PATH = PROJECT_ROOT / 'data' / 'asl-signs' / \
                'sign_to_prediction_index_map.json'

POPSIGN_RAW.mkdir(parents=True, exist_ok=True)
POPSIGN_TMP.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ──────────────────────────────────────────────
T_MAX        = 64
SHOULDER_EPS = 1e-5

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

IDX_LEFT_SHOULDER  = 40 + 11
IDX_RIGHT_SHOULDER = 40 + 12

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

SPLITS = ['train', 'val', 'test']

BASE_URL = 'https://signdata.cc.gatech.edu/data/popsign_v1_0/game'

# ── Sign map ───────────────────────────────────────────────
with open(SIGN_MAP_PATH) as f:
    sign_map = json.load(f)

# ══════════════════════════════════════════════════════════════
# CORE ETL FUNCTIONS
# ══════════════════════════════════════════════════════════════

def extract_signer_id(filename: str) -> str:
    """Parse signer ID from PopSign filename."""
    return Path(filename).stem.split('-', 1)[0]


def extract_raw_landmarks(video_path: Path) -> np.ndarray:
    """
    Extract 115 landmarks from one MP4 video.
    Returns (F, 115, 3) float32 with NaN for missing landmarks.
    Returns None if video cannot be decoded.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    frames = []

    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=0,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            rgb.flags.writeable = True

            arr = np.full((115, 3), np.nan, dtype=np.float32)

            if results.face_landmarks is not None:
                for i, idx in enumerate(FACE_LANDMARKS):
                    lm = results.face_landmarks.landmark[idx]
                    arr[i] = [lm.x, lm.y, lm.z]

            if results.pose_landmarks is not None:
                for i in range(33):
                    lm = results.pose_landmarks.landmark[i]
                    arr[40 + i] = [lm.x, lm.y, lm.z]

            if results.left_hand_landmarks is not None:
                for i in range(21):
                    lm = results.left_hand_landmarks.landmark[i]
                    arr[73 + i] = [lm.x, lm.y, lm.z]

            if results.right_hand_landmarks is not None:
                for i in range(21):
                    lm = results.right_hand_landmarks.landmark[i]
                    arr[94 + i] = [lm.x, lm.y, lm.z]

            frames.append(arr)

    cap.release()

    if len(frames) < 2:
        return None

    return np.stack(frames).astype(np.float32)


def process_to_v5(arr_raw: np.ndarray) -> np.ndarray:
    """
    Convert raw landmarks (F, 115, 3) to (64, 690) feature vector.
    Identical pipeline to etl_production.py.
    """
    n_frames = arr_raw.shape[0]

    # NaN imputation
    arr_flat = arr_raw.reshape(n_frames, -1)
    arr_imputed = (
        pd.DataFrame(arr_flat)
          .ffill(axis=0)
          .bfill(axis=0)
          .fillna(0.0)
          .values
          .astype(np.float32)
    ).reshape(n_frames, 115, 3)

    # Shoulder-relative normalisation
    normalised = arr_imputed.copy()
    for t in range(n_frames):
        l_sh   = arr_imputed[t, IDX_LEFT_SHOULDER]
        r_sh   = arr_imputed[t, IDX_RIGHT_SHOULDER]
        anchor = (l_sh + r_sh) / 2.0
        scale  = np.linalg.norm(l_sh - r_sh)
        scale  = max(scale, SHOULDER_EPS)
        normalised[t] = (arr_imputed[t] - anchor) / scale

    # Grouped position vector
    pos_flat = np.concatenate(
        [normalised[:, :, 0],
         normalised[:, :, 1],
         normalised[:, :, 2]],
        axis=1
    ).astype(np.float32)

    # Velocity
    vel_flat = np.zeros_like(pos_flat, dtype=np.float32)
    if n_frames > 1:
        vel_flat[1:] = pos_flat[1:] - pos_flat[:-1]

    # Center pad/crop to T=64
    if n_frames < T_MAX:
        pad_start  = (T_MAX - n_frames) // 2
        pos_result = np.zeros((T_MAX, 345), dtype=np.float32)
        vel_result = np.zeros((T_MAX, 345), dtype=np.float32)
        pos_result[pad_start:pad_start+n_frames] = pos_flat
        vel_result[pad_start:pad_start+n_frames] = vel_flat
    else:
        crop_start = (n_frames - T_MAX) // 2
        pos_result = pos_flat[crop_start:crop_start+T_MAX]
        vel_result = vel_flat[crop_start:crop_start+T_MAX]

    return np.concatenate(
        [pos_result, vel_result], axis=1
    ).astype(np.float32)


def download_tar(sign: str, split: str) -> Path:
    """
    Download one tar file with progress bar.
    Returns path to downloaded file.
    Retries up to 3 times on failure.
    """
    import urllib.request

    url      = f"{BASE_URL}/{split}/{sign}.tar"
    filename = f"popsign_v1_0-game-{split}-{sign}.tar"
    out_path = POPSIGN_RAW / filename

    if out_path.exists():
        size_gb = out_path.stat().st_size / 1e9
        if size_gb > 0.01:  # skip if file is not empty
            print(f"    [download] Already exists: {filename} "
                  f"({size_gb:.2f} GB)")
            return out_path

    # Progress hook
    last_report = [0]

    def progress_hook(block_count, block_size, total_size):
        downloaded = block_count * block_size
        if total_size > 0:
            pct = downloaded / total_size * 100
            downloaded_mb = downloaded / 1e6
            total_mb = total_size / 1e6
            # Report every 5%
            bucket = int(pct // 5)
            if bucket > last_report[0]:
                last_report[0] = bucket
                bar_len = 30
                filled  = int(bar_len * pct / 100)
                bar     = '█' * filled + '░' * (bar_len - filled)
                print(f"\r    [download] {bar} "
                      f"{pct:5.1f}% "
                      f"({downloaded_mb:.0f}/{total_mb:.0f} MB)",
                      end='', flush=True)

    for attempt in range(1, 4):
        try:
            print(f"    [download] {url}")
            print(f"    [download] Attempt {attempt}/3...")
            last_report[0] = 0

            urllib.request.urlretrieve(
                url, str(out_path), reporthook=progress_hook
            )
            print()  # newline after progress bar

            size_gb = out_path.stat().st_size / 1e9
            print(f"    [download] Done: {size_gb:.2f} GB")
            return out_path

        except Exception as e:
            print()  # newline after progress bar
            print(f"    [download] FAILED attempt {attempt}: {e}")
            if out_path.exists():
                out_path.unlink()
            if attempt < 3:
                wait = 10 * attempt
                print(f"    [download] Retrying in {wait}s...")
                time.sleep(wait)

    print(f"    [download] GAVE UP on {sign}/{split}")
    return None


def process_tar(tar_path: Path, sign: str, label: int):
    """
    Stream videos from one tar file, process each one.
    Returns (X_list, y_list, signer_list).
    Cleans up extracted files after each video.
    """
    X_list      = []
    y_list      = []
    signer_list = []
    n_success   = 0
    n_fail      = 0

    try:
        with tarfile.open(tar_path, 'r') as tar:
            members = [
                m for m in tar.getmembers()
                if m.isfile() and m.name.endswith('.mp4')
            ]

            total = len(members)
            print(f"    [process] {total} videos in {tar_path.name}")

            for i, member in enumerate(members):
                # Clean temp
                if POPSIGN_TMP.exists():
                    shutil.rmtree(POPSIGN_TMP)
                POPSIGN_TMP.mkdir(parents=True, exist_ok=True)

                try:
                    # Extract one video
                    tar.extract(member, path=POPSIGN_TMP)
                    video_path = POPSIGN_TMP / member.name

                    # Parse signer
                    signer_id = extract_signer_id(video_path.name)

                    # Extract landmarks
                    arr_raw = extract_raw_landmarks(video_path)
                    if arr_raw is None:
                        n_fail += 1
                        continue

                    # Process to v5
                    feat = process_to_v5(arr_raw)
                    X_list.append(feat)
                    y_list.append(label)
                    signer_list.append(signer_id)
                    n_success += 1

                except Exception as e:
                    n_fail += 1
                    continue

                # Progress every 50 videos
                if (i + 1) % 50 == 0 or (i + 1) == total:
                    pct = (i + 1) / total * 100
                    print(f"    [process] {i+1}/{total} "
                          f"({pct:.0f}%) — "
                          f"ok={n_success} fail={n_fail}")

    except Exception as e:
        print(f"    [process] TAR ERROR: {e}")

    # Final cleanup
    if POPSIGN_TMP.exists():
        shutil.rmtree(POPSIGN_TMP)

    return X_list, y_list, signer_list, n_success, n_fail


# ══════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("PopSign ETL Pipeline — Automated + Resumable")
    print("=" * 70)
    print(f"  Signs:      {len(CONVERSATIONAL_SUBSET)}")
    print(f"  Splits:     {SPLITS}")
    print(f"  Output:     {OUTPUT_DIR}")
    print(f"  Checkpoints:{CHECKPOINT_DIR}")
    print("=" * 70)
    print()

    # ── Progress tracking ──────────────────────────────────
    progress_path = OUTPUT_DIR / 'progress.json'
    if progress_path.exists():
        with open(progress_path) as f:
            progress = json.load(f)
    else:
        progress = {'completed': [], 'failed': []}

    completed_signs = set(progress['completed'])

    total_signs = len(CONVERSATIONAL_SUBSET)
    done_count  = len(completed_signs)

    print(f"  Previously completed: {done_count}/{total_signs}")
    print(f"  Remaining:            {total_signs - done_count}")
    print()

    # ── Process each sign ──────────────────────────────────
    global_start = time.time()

    for sign_idx, sign in enumerate(CONVERSATIONAL_SUBSET, 1):

        if sign in completed_signs:
            print(f"[{sign_idx}/{total_signs}] {sign.upper()} "
                  f"— SKIPPED (already done)")
            continue

        # Check sign exists in our vocabulary
        if sign not in sign_map:
            print(f"[{sign_idx}/{total_signs}] {sign.upper()} "
                  f"— SKIPPED (not in sign_map)")
            progress['failed'].append(sign)
            continue

        label = sign_map[sign]

        print()
        print(f"[{sign_idx}/{total_signs}] "
              f"{'='*50}")
        print(f"  Processing: {sign.upper()} (label={label})")
        print(f"  {'='*50}")

        sign_start = time.time()

        all_X       = []
        all_y       = []
        all_signers = []
        sign_ok     = True

        for split in SPLITS:
            print(f"  --- Split: {split} ---")

            # Step 1: Download
            tar_path = download_tar(sign, split)

            if tar_path is None:
                print(f"    Download failed for {sign}/{split} "
                      f"— skipping split")
                continue

            # Step 2: Process all videos in tar
            X_list, y_list, signer_list, n_ok, n_fail = \
                process_tar(tar_path, sign, label)

            all_X.extend(X_list)
            all_y.extend(y_list)
            all_signers.extend(signer_list)

            print(f"    Split {split}: "
                  f"{n_ok} processed, {n_fail} failed")

            # Step 3: Delete tar to free space
            try:
                tar_path.unlink()
                print(f"    Deleted: {tar_path.name}")
            except Exception as e:
                print(f"    WARNING: could not delete tar: {e}")

        # ── Save per-sign checkpoint ───────────────────────
        if len(all_X) > 0:
            X_sign = np.stack(all_X).astype(np.float32)
            y_sign = np.array(all_y, dtype=np.int64)
            signers_sign = np.array(all_signers)

            ckpt_path = CHECKPOINT_DIR / f'{sign}.npz'
            np.savez_compressed(
                ckpt_path,
                X=X_sign,
                y=y_sign,
                signers=signers_sign,
            )

            sign_time = time.time() - sign_start
            elapsed   = time.time() - global_start
            remaining = total_signs - sign_idx
            eta       = (elapsed / sign_idx) * remaining

            print()
            print(f"  ✓ {sign.upper()} complete: "
                  f"{len(all_X)} samples, "
                  f"{len(set(all_signers))} signers")
            print(f"    Checkpoint: {ckpt_path.name} "
                  f"({ckpt_path.stat().st_size/1e6:.1f} MB)")
            print(f"    Sign time:  {sign_time/60:.1f} min")
            print(f"    Total time: {elapsed/60:.1f} min")
            print(f"    ETA:        {eta/60:.1f} min "
                  f"({eta/3600:.1f} hours)")

            # Update progress
            progress['completed'].append(sign)
            completed_signs.add(sign)

        else:
            print(f"  ✗ {sign.upper()} FAILED — no samples processed")
            progress['failed'].append(sign)

        # Save progress after every sign
        with open(progress_path, 'w') as f:
            json.dump(progress, f, indent=2)

        # Force garbage collection
        del all_X, all_y, all_signers
        gc.collect()

    # ══════════════════════════════════════════════════════════
    # COMBINE ALL SIGN CHECKPOINTS INTO FINAL ARRAYS
    # ══════════════════════════════════════════════════════════
    print()
    print("=" * 70)
    print("Combining all sign checkpoints into final arrays")
    print("=" * 70)

    all_X       = []
    all_y       = []
    all_signers = []
    sign_counts = {}

    for sign in CONVERSATIONAL_SUBSET:
        ckpt_path = CHECKPOINT_DIR / f'{sign}.npz'
        if not ckpt_path.exists():
            print(f"  WARNING: no checkpoint for {sign}")
            continue

        data = np.load(ckpt_path, allow_pickle=True)
        X    = data['X']
        y    = data['y']
        s    = data['signers']

        all_X.append(X)
        all_y.append(y)
        all_signers.extend(s.tolist())
        sign_counts[sign] = len(X)

        print(f"  {sign:<20s}: {len(X):>5d} samples, "
              f"{len(set(s)):>3d} signers")

    if len(all_X) == 0:
        print("ERROR: No data to combine!")
        return

    X_all = np.concatenate(all_X, axis=0).astype(np.float32)
    y_all = np.concatenate(all_y, axis=0).astype(np.int64)
    signers_all = np.array(all_signers)

    print()
    print(f"  Combined: {X_all.shape}")
    print(f"  Unique signs:   {len(np.unique(y_all))}")
    print(f"  Unique signers: {len(set(all_signers))}")
    print()

    # ── Save final arrays (no split — all used for training) ─
    np.save(OUTPUT_DIR / 'X_all.npy', X_all)
    np.save(OUTPUT_DIR / 'y_all.npy', y_all)
    np.save(OUTPUT_DIR / 'signers_all.npy', signers_all)

    with open(OUTPUT_DIR / 'sign_counts.json', 'w') as f:
        json.dump(sign_counts, f, indent=2)

    with open(OUTPUT_DIR / 'sign_map_used.json', 'w') as f:
        json.dump(
            {s: sign_map[s] for s in sign_counts.keys()},
            f, indent=2
        )

    # ── Final summary ──────────────────────────────────────
    total_time = time.time() - global_start
    total_size = sum(
        f.stat().st_size for f in OUTPUT_DIR.iterdir()
        if f.suffix in {'.npy', '.json'}
    )

    print("=" * 70)
    print("PopSign ETL Complete")
    print("=" * 70)
    print(f"  Total samples:   {len(X_all):,}")
    print(f"  Unique signs:    {len(np.unique(y_all))}")
    print(f"  Unique signers:  {len(set(all_signers))}")
    print(f"  Output size:     {total_size/1e9:.2f} GB")
    print(f"  Total time:      {total_time/3600:.1f} hours")
    print(f"  Output dir:      {OUTPUT_DIR}")
    print()
    print(f"  Completed: {len(progress['completed'])}")
    print(f"  Failed:    {len(progress['failed'])}")
    if progress['failed']:
        print(f"  Failed signs: {progress['failed']}")
    print()
    print("  Next: Experiment 9 — Finetune on combined")
    print("    ISLR + ASL Citizen + Personal + PopSign")
    print("=" * 70)


if __name__ == '__main__':
    main()