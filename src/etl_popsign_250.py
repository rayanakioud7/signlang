# ══════════════════════════════════════════════════════════════
# src/etl_popsign_250.py
# Full 250-sign PopSign ETL — Split-Aware + Resumable
#
# Downloads and processes ALL 250 PopSign signs.
# Keeps train/val/test splits SEPARATE per sign.
# Saves per-sign checkpoints for resumability.
# Streams videos one at a time for minimal storage.
#
# Output: data/popsign_250_checkpoints/{sign}_{split}.npz
#         data/processed_popsign_250/  (final combined arrays)
#
# Run:  python -m src.etl_popsign_250
# Time: ~3-4 days depending on internet speed
# Peak storage: ~6 GB at any time
# ══════════════════════════════════════════════════════════════

import os
import gc
import sys
import json
import time
import shutil
import tarfile
import urllib.request
import traceback
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from collections import defaultdict

import mediapipe as mp

# ── Paths ──────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).resolve().parent.parent
POPSIGN_RAW    = PROJECT_ROOT / 'data' / 'popsign_raw'
POPSIGN_TMP    = PROJECT_ROOT / 'data' / 'popsign_tmp'
CHECKPOINT_DIR = PROJECT_ROOT / 'data' / 'popsign_250_checkpoints'
OUTPUT_DIR     = PROJECT_ROOT / 'data' / 'processed_popsign_250'
SIGN_MAP_PATH  = PROJECT_ROOT / 'data' / 'asl-signs' / \
                 'sign_to_prediction_index_map.json'

POPSIGN_RAW.mkdir(parents=True, exist_ok=True)
POPSIGN_TMP.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ──────────────────────────────────────────────
T_MAX        = 64
SHOULDER_EPS = 1e-5
BASE_URL     = 'https://signdata.cc.gatech.edu/data/popsign_v1_0/game'
SPLITS       = ['train', 'val', 'test']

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

# ── Sign map ───────────────────────────────────────────────
with open(SIGN_MAP_PATH) as f:
    sign_map = json.load(f)

ALL_SIGNS = sorted(sign_map.keys())

# ══════════════════════════════════════════════════════════════
# CORE ETL FUNCTIONS
# ══════════════════════════════════════════════════════════════

def extract_signer_id(filename: str) -> str:
    return Path(filename).stem.split('-', 1)[0]


def extract_raw_landmarks(video_path: Path) -> np.ndarray:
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
    n_frames = arr_raw.shape[0]

    arr_flat = arr_raw.reshape(n_frames, -1)
    arr_imputed = (
        pd.DataFrame(arr_flat)
          .ffill(axis=0)
          .bfill(axis=0)
          .fillna(0.0)
          .values
          .astype(np.float32)
    ).reshape(n_frames, 115, 3)

    normalised = arr_imputed.copy()
    for t in range(n_frames):
        l_sh   = arr_imputed[t, IDX_LEFT_SHOULDER]
        r_sh   = arr_imputed[t, IDX_RIGHT_SHOULDER]
        anchor = (l_sh + r_sh) / 2.0
        scale  = np.linalg.norm(l_sh - r_sh)
        scale  = max(scale, SHOULDER_EPS)
        normalised[t] = (arr_imputed[t] - anchor) / scale

    pos_flat = np.concatenate(
        [normalised[:, :, 0],
         normalised[:, :, 1],
         normalised[:, :, 2]],
        axis=1
    ).astype(np.float32)

    vel_flat = np.zeros_like(pos_flat, dtype=np.float32)
    if n_frames > 1:
        vel_flat[1:] = pos_flat[1:] - pos_flat[:-1]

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
    url      = f"{BASE_URL}/{split}/{sign}.tar"
    filename = f"popsign_v1_0-game-{split}-{sign}.tar"
    out_path = POPSIGN_RAW / filename

    if out_path.exists():
        size_gb = out_path.stat().st_size / 1e9
        if size_gb > 0.5:
            print(f"    [download] Already exists: {filename} "
                  f"({size_gb:.2f} GB)")
            return out_path
        else:
            print(f"    [download] Incomplete ({size_gb:.2f} GB) "
                  f"— re-downloading")
            out_path.unlink()

    last_report = [0]

    def progress_hook(block_count, block_size, total_size):
        downloaded = block_count * block_size
        if total_size > 0:
            pct = downloaded / total_size * 100
            downloaded_mb = downloaded / 1e6
            total_mb = total_size / 1e6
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
            print()

            size_gb = out_path.stat().st_size / 1e9
            print(f"    [download] Done: {size_gb:.2f} GB")
            return out_path

        except Exception as e:
            print()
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
                if POPSIGN_TMP.exists():
                    shutil.rmtree(POPSIGN_TMP)
                POPSIGN_TMP.mkdir(parents=True, exist_ok=True)

                try:
                    tar.extract(member, path=POPSIGN_TMP)
                    video_path = POPSIGN_TMP / member.name

                    signer_id = extract_signer_id(video_path.name)

                    arr_raw = extract_raw_landmarks(video_path)
                    if arr_raw is None:
                        n_fail += 1
                        continue

                    # Check real frames
                    real_frames = (
                        ~np.isnan(arr_raw).all(axis=(1, 2))
                    ).sum()
                    if real_frames < 2:
                        n_fail += 1
                        continue

                    feat = process_to_v5(arr_raw)

                    # Final NaN check
                    if np.isnan(feat).any():
                        n_fail += 1
                        continue

                    X_list.append(feat)
                    y_list.append(label)
                    signer_list.append(signer_id)
                    n_success += 1

                except Exception:
                    n_fail += 1
                    continue

                if (i + 1) % 50 == 0 or (i + 1) == total:
                    pct = (i + 1) / total * 100
                    print(f"    [process] {i+1}/{total} "
                          f"({pct:.0f}%) — "
                          f"ok={n_success} fail={n_fail}")

    except Exception as e:
        print(f"    [process] TAR ERROR: {e}")

    if POPSIGN_TMP.exists():
        shutil.rmtree(POPSIGN_TMP)

    return X_list, y_list, signer_list, n_success, n_fail


# ══════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("PopSign 250-Sign ETL — Split-Aware + Resumable")
    print("=" * 70)
    print(f"  Signs:       {len(ALL_SIGNS)}")
    print(f"  Splits:      {SPLITS}")
    print(f"  Checkpoints: {CHECKPOINT_DIR}")
    print(f"  Output:      {OUTPUT_DIR}")
    print("=" * 70)
    print()

    # ── Progress tracking ──────────────────────────────────
    progress_path = OUTPUT_DIR / 'progress_250.json'
    if progress_path.exists():
        with open(progress_path) as f:
            progress = json.load(f)
    else:
        progress = {
            'completed_splits': {},
            'completed_signs': [],
            'failed': [],
        }

    completed_signs = set(progress['completed_signs'])
    completed_splits = progress.get('completed_splits', {})

    total_signs = len(ALL_SIGNS)
    done_count  = len(completed_signs)

    print(f"  Previously completed signs: {done_count}/{total_signs}")
    print(f"  Remaining:                  {total_signs - done_count}")
    print()

    global_start = time.time()

    for sign_idx, sign in enumerate(ALL_SIGNS, 1):

        if sign in completed_signs:
            continue

        if sign not in sign_map:
            continue

        label = sign_map[sign]

        print()
        print(f"[{sign_idx}/{total_signs}] "
              f"{'='*55}")
        print(f"  Processing: {sign.upper()} (label={label})")
        print(f"  {'='*55}")

        sign_start = time.time()
        sign_ok    = True

        # Track which splits are already done for this sign
        sign_completed_splits = set(
            completed_splits.get(sign, [])
        )

        for split in SPLITS:
            ckpt_name = f'{sign}_{split}.npz'
            ckpt_path = CHECKPOINT_DIR / ckpt_name

            # Skip if this specific split is already done
            if split in sign_completed_splits and ckpt_path.exists():
                print(f"  --- Split: {split} --- SKIPPED (done)")
                continue

            print(f"  --- Split: {split} ---")

            # Download
            tar_path = download_tar(sign, split)

            if tar_path is None:
                print(f"    Download failed — skipping {sign}/{split}")
                continue

            # Process
            X_list, y_list, signer_list, n_ok, n_fail = \
                process_tar(tar_path, sign, label)

            print(f"    Split {split}: "
                  f"{n_ok} processed, {n_fail} failed")

            # Save per-sign per-split checkpoint
            if len(X_list) > 0:
                X_split = np.stack(X_list).astype(np.float32)
                y_split = np.array(y_list, dtype=np.int64)
                s_split = np.array(signer_list)

                np.savez_compressed(
                    ckpt_path,
                    X=X_split,
                    y=y_split,
                    signers=s_split,
                )

                print(f"    Saved: {ckpt_name} "
                      f"({ckpt_path.stat().st_size/1e6:.1f} MB)")

                del X_split, y_split, s_split
            else:
                print(f"    WARNING: no samples for {sign}/{split}")

            # Delete tar
            try:
                tar_path.unlink()
                print(f"    Deleted: {tar_path.name}")
            except Exception as e:
                print(f"    WARNING: could not delete tar: {e}")

            # Mark this split as done
            if sign not in completed_splits:
                completed_splits[sign] = []
            completed_splits[sign].append(split)

            # Save progress after each split
            progress['completed_splits'] = completed_splits
            with open(progress_path, 'w') as f:
                json.dump(progress, f, indent=2)

            del X_list, y_list, signer_list
            gc.collect()

        # Check if all 3 splits are done for this sign
        sign_splits_done = set(completed_splits.get(sign, []))
        if set(SPLITS).issubset(sign_splits_done):
            progress['completed_signs'].append(sign)
            completed_signs.add(sign)

            sign_time = time.time() - sign_start
            elapsed   = time.time() - global_start
            remaining = total_signs - sign_idx
            signs_done = sign_idx - (total_signs - len(ALL_SIGNS)
                                     + len(completed_signs))
            if signs_done > 0:
                eta = (elapsed / max(signs_done, 1)) * remaining
            else:
                eta = 0

            # Count total samples for this sign
            total_sign_samples = 0
            total_sign_signers = set()
            for sp in SPLITS:
                cp = CHECKPOINT_DIR / f'{sign}_{sp}.npz'
                if cp.exists():
                    d = np.load(cp, allow_pickle=True)
                    total_sign_samples += len(d['X'])
                    total_sign_signers.update(
                        str(s) for s in d['signers'])

            print()
            print(f"  ✓ {sign.upper()} complete: "
                  f"{total_sign_samples} samples, "
                  f"{len(total_sign_signers)} signers")
            print(f"    Sign time:  {sign_time/60:.1f} min")
            print(f"    Total time: {elapsed/60:.1f} min")
            print(f"    ETA:        {eta/60:.1f} min "
                  f"({eta/3600:.1f} hours)")

        # Save progress after each sign
        progress['completed_splits'] = completed_splits
        with open(progress_path, 'w') as f:
            json.dump(progress, f, indent=2)

        gc.collect()

    # ══════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ══════════════════════════════════════════════════════════
    total_time = time.time() - global_start

    print()
    print("=" * 70)
    print("PopSign 250-Sign ETL Complete")
    print("=" * 70)
    print(f"  Completed signs: {len(completed_signs)}/{total_signs}")
    print(f"  Total time:      {total_time/3600:.1f} hours")
    print(f"  Checkpoints:     {CHECKPOINT_DIR}")
    print()

    # Count total samples across all checkpoints
    total_train = 0
    total_val   = 0
    total_test  = 0

    for sign in ALL_SIGNS:
        for split, counter in [
            ('train', 'total_train'),
            ('val',   'total_val'),
            ('test',  'total_test'),
        ]:
            cp = CHECKPOINT_DIR / f'{sign}_{split}.npz'
            if cp.exists():
                d = np.load(cp, allow_pickle=True)
                n = len(d['X'])
                if split == 'train':
                    total_train += n
                elif split == 'val':
                    total_val += n
                else:
                    total_test += n

    print(f"  Total train samples: {total_train:,}")
    print(f"  Total val samples:   {total_val:,}")
    print(f"  Total test samples:  {total_test:,}")
    print(f"  Grand total:         "
          f"{total_train+total_val+total_test:,}")
    print()
    print("  Next: Build signer-independent split for all 250 signs")
    print("        Then train the final 250-sign production model")
    print("=" * 70)


if __name__ == '__main__':
    main()