# ══════════════════════════════════════════════════════════════
# src/etl_asl_citizen.py
# ETL pipeline for ASL Citizen .pose files
#
# Input:  data/asl_citizen/*.pose  (~2,335 files)
# Output: data/processed_asl_citizen/
#           X_train.npy  (N_train, 64, 690)  float32
#           y_train.npy  (N_train,)           int64
#           X_val.npy    (N_val,   64, 690)   float32
#           y_val.npy    (N_val,)             int64
#           X_test.npy   (N_test,  64, 690)   float32
#           y_test.npy   (N_test,)            int64
#           signer_ids.npy (N_total,)         str
#           sign_map.json
#
# Split strategy: signer-independent
#   Each .pose filename encodes a unique signer ID prefix.
#   We split by signer to prevent data leakage.
#
# Run: python -m src.etl_asl_citizen
# ══════════════════════════════════════════════════════════════

import os
import gc
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from joblib import Parallel, delayed
from tqdm import tqdm
from pose_format import Pose

# ── Paths ──────────────────────────────────────────────────
PROJECT_ROOT     = Path(__file__).resolve().parent.parent
ASL_CITIZEN_DIR  = PROJECT_ROOT / 'data' / 'asl_citizen'
OUTPUT_DIR       = PROJECT_ROOT / 'data' / 'processed_asl_citizen'
SIGN_MAP_PATH    = PROJECT_ROOT / 'data' / 'asl-signs' / \
                   'sign_to_prediction_index_map.json'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants (must match config.py and etl_production.py) ─
T_MAX        = 64
SHOULDER_EPS = 1e-5

# Selected face landmark indices (MediaPipe face mesh)
FACE_LANDMARK_INDICES = [
    107, 105, 66, 63, 70,
    336, 334, 293, 296, 300,
    33, 160, 158, 133, 153, 144,
    362, 385, 387, 263, 373, 380,
    61, 40, 0, 267, 291,
    146, 17, 375,
    78, 82, 13, 312, 308, 14,
    1, 2, 98, 327,
]

# ASL Citizen component offsets (fixed for all .pose files)
POSE_OFFSET  = 0    # 33 points
FACE_OFFSET  = 33   # 468 points
LH_OFFSET    = 501  # 21 points
RH_OFFSET    = 522  # 21 points
# POSE_WORLD_LANDMARKS at 543 — ignored

# Shoulder indices within our 115-landmark array
# Order: face(40) → pose(33) → left_hand(21) → right_hand(21)
IDX_LEFT_SHOULDER  = 40 + 11   # = 51
IDX_RIGHT_SHOULDER = 40 + 12   # = 52

# ── Sign name extraction ───────────────────────────────────

def extract_sign_name(filename: str) -> str:
    """
    Extract sign name from ASL Citizen filename.

    Examples:
        '0004934454947953526-PIG.pose'       → 'pig'
        '00015575668519507424-CANDY 1.pose'  → 'candy 1'
        '2406077744379418-POSSIBLE.pose'     → 'possible'

    Numbering suffixes like 'CANDY 1' indicate variant signs.
    We strip the number suffix to get the base sign name.
    """
    basename = Path(filename).stem          # remove .pose
    name     = basename.split('-', 1)[-1]  # remove ID prefix
    name     = name.strip().lower()

    # Strip variant numbers: 'candy 1' → 'candy', 'bury 1' → 'bury'
    # BUT keep signs that ARE in our vocabulary as-is first
    return name


def extract_signer_id(filename: str) -> str:
    """
    Extract a signer identifier from the filename prefix.

    ASL Citizen filenames encode the video ID which implicitly
    encodes the signer. We use the first 4 digits as a
    signer proxy for the split.

    '0004934454947953526-PIG.pose' → '0004'
    """
    basename = Path(filename).stem
    prefix   = basename.split('-')[0]
    # Use first 4 characters as signer group
    return prefix[:4]


# ── Core processing function ───────────────────────────────

def process_one_pose_file(file_path: Path):
    """
    Process one ASL Citizen .pose file into a (64, 690) array.

    Returns:
        (feature_vector, sign_name, signer_id) on success
        None on failure

    Feature vector layout: [pos(345) | vel(345)] grouped
    Identical to etl_production.py output.
    """
    try:
        # ── Load ───────────────────────────────────────────
        with open(file_path, 'rb') as f:
            pose = Pose.read(f.read())

        data     = np.array(pose.body.data)   # (F, 1, 576, 3)
        n_frames = data.shape[0]

        if n_frames < 2:
            return None

        # ── Extract 115 landmarks in our order ─────────────
        # Order: face(40) → pose(33) → left_hand(21) → right_hand(21)
        arr = np.zeros((n_frames, 115, 3), dtype=np.float32)

        # Face: 40 selected landmarks from 468
        face_all       = data[:, 0, FACE_OFFSET:FACE_OFFSET+468, :]
        arr[:, 0:40,   :] = face_all[:, FACE_LANDMARK_INDICES, :]

        # Pose: all 33 landmarks
        arr[:, 40:73,  :] = data[:, 0, POSE_OFFSET:POSE_OFFSET+33, :]

        # Left hand: all 21 landmarks
        arr[:, 73:94,  :] = data[:, 0, LH_OFFSET:LH_OFFSET+21, :]

        # Right hand: all 21 landmarks
        arr[:, 94:115, :] = data[:, 0, RH_OFFSET:RH_OFFSET+21, :]

        # ── Normalise: shoulder-relative per frame ──────────
        normalised = arr.copy()
        for t in range(n_frames):
            l_sh   = arr[t, IDX_LEFT_SHOULDER]
            r_sh   = arr[t, IDX_RIGHT_SHOULDER]
            anchor = (l_sh + r_sh) / 2.0
            scale  = np.linalg.norm(l_sh - r_sh)
            scale  = max(scale, SHOULDER_EPS)
            normalised[t] = (arr[t] - anchor) / scale

        # ── Build grouped position vector (F, 345) ──────────
        # Layout: [x_0..x_114 | y_0..y_114 | z_0..z_114]
        pos_flat = np.concatenate(
            [normalised[:, :, 0],
             normalised[:, :, 1],
             normalised[:, :, 2]],
            axis=1
        ).astype(np.float32)

        # ── Velocity: frame-to-frame displacement (F, 345) ──
        # Computed before padding so boundaries are clean
        vel_flat = np.zeros_like(pos_flat, dtype=np.float32)
        if n_frames > 1:
            vel_flat[1:] = pos_flat[1:] - pos_flat[:-1]

        # ── Temporal: center-pad or center-crop to T=64 ─────
        if n_frames < T_MAX:
            pad_start  = (T_MAX - n_frames) // 2
            pos_result = np.zeros((T_MAX, 345), dtype=np.float32)
            vel_result = np.zeros((T_MAX, 345), dtype=np.float32)
            pos_result[pad_start:pad_start + n_frames] = pos_flat
            vel_result[pad_start:pad_start + n_frames] = vel_flat
        else:
            crop_start = (n_frames - T_MAX) // 2
            pos_result = pos_flat[crop_start:crop_start + T_MAX]
            vel_result = vel_flat[crop_start:crop_start + T_MAX]

        # ── Concatenate [position | velocity] → (64, 690) ───
        result = np.concatenate(
            [pos_result, vel_result], axis=1
        ).astype(np.float32)

        # ── Extract metadata ─────────────────────────────────
        sign_name = extract_sign_name(file_path.name)
        signer_id = extract_signer_id(file_path.name)

        return result, sign_name, signer_id

    except Exception as e:
        print(f"  ERROR: {file_path.name}: {e}")
        return None


# ══════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("ASL Citizen ETL Pipeline")
    print("=" * 65)
    print()

    # ── Load Google ISLR sign map ──────────────────────────
    # We use the same 250-class index mapping as Google ISLR
    # so ASL Citizen labels map to the same class indices
    with open(SIGN_MAP_PATH) as f:
        sign_map = json.load(f)

    # Build lowercase version for matching
    sign_map_lower = {k.lower(): v for k, v in sign_map.items()}

    print(f"Google ISLR vocabulary: {len(sign_map)} signs")
    print()

    # ── Define our 67 conversational signs ────────────────
    CONVERSATIONAL_SUBSET = [
        'hello', 'bye', 'yes', 'no', 'please', 'thankyou',
        'mom', 'dad', 'boy', 'girl', 'man',
        'brother', 'uncle', 'aunt', 'grandma',
        'bird', 'pig', 'cow', 'tiger', 'horse',
        'elephant', 'lion', 'frog', 'zebra', 'wolf',
        'drink', 'water', 'milk', 'apple', 'carrot',
        'fish', 'cereal',
        'go', 'jump', 'dance', 'find', 'look',
        'read', 'talk', 'think', 'open', 'close',
        'happy', 'sad', 'mad', 'cry', 'smile',
        'sick', 'hungry', 'thirsty',
        'clean', 'hot', 'wet', 'dry', 'loud',
        'quiet', 'fast', 'cute',
        'who', 'where', 'why',
        'now', 'later', 'tomorrow', 'yesterday',
        'morning', 'night',
    ]
    subset_set = set(CONVERSATIONAL_SUBSET)

    # ── Find all .pose files ───────────────────────────────
    all_files = sorted(ASL_CITIZEN_DIR.glob('*.pose'))
    print(f"Total .pose files found: {len(all_files):,}")

    # Pre-filter: only files whose sign name is in our subset
    # This handles variant signs like 'CANDY 1' → skip
    # and exact matches like 'PIG' → keep
    eligible = []
    skipped_signs = set()

    for f in all_files:
        sign = extract_sign_name(f.name)

        # Try exact match first
        if sign in subset_set and sign in sign_map_lower:
            eligible.append((f, sign))
            continue

        # Try stripping variant number: 'candy 1' → 'candy'
        base_sign = sign.rsplit(' ', 1)[0] if ' ' in sign else sign
        if base_sign in subset_set and base_sign in sign_map_lower:
            eligible.append((f, base_sign))
            continue

        skipped_signs.add(sign)

    print(f"Eligible files (in our 67-sign subset): {len(eligible):,}")
    print(f"Skipped (not in subset): {len(all_files) - len(eligible):,}")
    print()

    # ── Process all eligible files ─────────────────────────
    print("Processing files...")

    def process_wrapper(item):
        file_path, canonical_sign = item
        result = process_one_pose_file(file_path)
        if result is None:
            return None
        feature_vec, _, signer_id = result
        return feature_vec, canonical_sign, signer_id

    raw_results = Parallel(n_jobs=6)(
        delayed(process_wrapper)(item)
        for item in tqdm(eligible, desc='ETL')
    )

    # Filter failures
    valid = [r for r in raw_results if r is not None]
    print(f"\nProcessed successfully: {len(valid):,} / {len(eligible):,}")
    print(f"Failed: {len(eligible) - len(valid):,}")
    print()

    if len(valid) == 0:
        raise RuntimeError("No files processed successfully.")

    # ── Build arrays ───────────────────────────────────────
    X_all      = np.stack([r[0] for r in valid]).astype(np.float32)
    signs_all  = [r[1] for r in valid]
    signers_all= [r[2] for r in valid]

    # Convert sign names to class indices (same as Google ISLR)
    y_all = np.array(
        [sign_map_lower[s] for s in signs_all],
        dtype=np.int64
    )

    print(f"X_all shape: {X_all.shape}")
    print(f"y_all shape: {y_all.shape}")
    print(f"Unique classes: {len(np.unique(y_all))}")
    print()

    # ── Sign distribution ──────────────────────────────────
    sign_counts = defaultdict(int)
    for s in signs_all:
        sign_counts[s] += 1

    print("Samples per sign:")
    for sign in sorted(sign_counts.keys()):
        print(f"  {sign:<20s}: {sign_counts[sign]:>3d}")
    print()

    # ── Signer-independent split ───────────────────────────
    # ASL Citizen does not have explicit signer IDs in metadata.
    # We use the filename prefix as a signer proxy.
    # Split: 80% train, 10% val, 10% test by signer groups.
    unique_signers = sorted(set(signers_all))
    print(f"Unique signer groups: {len(unique_signers)}")

    n_signers  = len(unique_signers)
    n_val      = max(1, int(n_signers * 0.10))
    n_test     = max(1, int(n_signers * 0.10))
    n_train    = n_signers - n_val - n_test

    # Deterministic split using sorted signer IDs
    train_signers = set(unique_signers[:n_train])
    val_signers   = set(unique_signers[n_train:n_train + n_val])
    test_signers  = set(unique_signers[n_train + n_val:])

    print(f"Train signers: {len(train_signers)}")
    print(f"Val signers:   {len(val_signers)}")
    print(f"Test signers:  {len(test_signers)}")

    # Build masks
    train_mask = np.array(
        [s in train_signers for s in signers_all])
    val_mask   = np.array(
        [s in val_signers   for s in signers_all])
    test_mask  = np.array(
        [s in test_signers  for s in signers_all])

    X_train = X_all[train_mask]
    y_train = y_all[train_mask]
    X_val   = X_all[val_mask]
    y_val   = y_all[val_mask]
    X_test  = X_all[test_mask]
    y_test  = y_all[test_mask]

    print()
    print("Split results:")
    print(f"  Train: {X_train.shape}  ({X_train.nbytes/1e6:.1f} MB)")
    print(f"  Val:   {X_val.shape}")
    print(f"  Test:  {X_test.shape}")

    # Verify no overlap
    assert len(train_signers & val_signers)  == 0
    assert len(train_signers & test_signers) == 0
    assert len(val_signers   & test_signers) == 0
    print()
    print("Signer overlap: 0 ✓")

    # ── Verify all classes present in train ────────────────
    train_classes = set(np.unique(y_train))
    all_classes   = set(np.unique(y_all))
    missing_from_train = all_classes - train_classes
    if missing_from_train:
        print(f"WARNING: {len(missing_from_train)} classes missing "
              f"from training set: {missing_from_train}")
    else:
        print(f"All {len(all_classes)} classes present in train ✓")

    # ── Save arrays ────────────────────────────────────────
    print()
    print("Saving arrays...")

    np.save(OUTPUT_DIR / 'X_train.npy', X_train)
    np.save(OUTPUT_DIR / 'y_train.npy', y_train)
    np.save(OUTPUT_DIR / 'X_val.npy',   X_val)
    np.save(OUTPUT_DIR / 'y_val.npy',   y_val)
    np.save(OUTPUT_DIR / 'X_test.npy',  X_test)
    np.save(OUTPUT_DIR / 'y_test.npy',  y_test)

    # Save signer IDs for reference
    np.save(OUTPUT_DIR / 'signer_ids.npy',
            np.array(signers_all))

    # Save sign map used
    with open(OUTPUT_DIR / 'sign_map_used.json', 'w') as f:
        json.dump(
            {s: sign_map_lower[s] for s in sign_counts.keys()},
            f, indent=2
        )

    print(f"  Saved to: {OUTPUT_DIR}")
    print()

    # ── Final summary ──────────────────────────────────────
    total_size = sum(
        (OUTPUT_DIR / f).stat().st_size
        for f in ['X_train.npy', 'X_val.npy', 'X_test.npy']
    )

    print("=" * 65)
    print("ASL Citizen ETL Complete")
    print("=" * 65)
    print(f"  Total samples:   {len(valid):,}")
    print(f"  Train:           {len(X_train):,}")
    print(f"  Val:             {len(X_val):,}")
    print(f"  Test:            {len(X_test):,}")
    print(f"  Classes:         {len(all_classes)}")
    print(f"  Array size:      {total_size/1e6:.1f} MB")
    print(f"  Output:          {OUTPUT_DIR}")
    print()
    print("Next step: Experiment 7 — Finetune v5 on combined")
    print("  Google ISLR + ASL Citizen data")
    print("=" * 65)


if __name__ == '__main__':
    main()