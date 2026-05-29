# ══════════════════════════════════════════════════════════════
# download_asl_citizen.py
# Download only the 67-sign subset from ASL Citizen poses
#
# Run: python download_asl_citizen.py
# Output: data/asl_citizen/  (~1.5 GB)
# ══════════════════════════════════════════════════════════════

import os
import time
from pathlib import Path
from huggingface_hub import hf_hub_download, list_repo_files

# ── Configuration ──────────────────────────────────────────
REPO_ID    = 'SorensenAI/asl-citizen-poses'
REPO_TYPE  = 'dataset'
OUTPUT_DIR = Path(__file__).parent / 'data' / 'asl_citizen'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Our 67 conversational signs (uppercase to match filenames)
CONVERSATIONAL_SUBSET = {
    'HELLO', 'BYE', 'YES', 'NO', 'PLEASE', 'THANKYOU',
    'MOM', 'DAD', 'BOY', 'GIRL', 'MAN',
    'BROTHER', 'UNCLE', 'AUNT', 'GRANDMA',
    'BIRD', 'PIG', 'COW', 'TIGER', 'HORSE',
    'ELEPHANT', 'LION', 'FROG', 'ZEBRA', 'WOLF',
    'DRINK', 'WATER', 'MILK', 'APPLE', 'CARROT', 'FISH', 'CEREAL',
    'GO', 'JUMP', 'DANCE', 'FIND', 'LOOK',
    'READ', 'TALK', 'THINK', 'OPEN', 'CLOSE',
    'HAPPY', 'SAD', 'MAD', 'CRY', 'SMILE',
    'SICK', 'HUNGRY', 'THIRSTY',
    'CLEAN', 'HOT', 'WET', 'DRY', 'LOUD', 'QUIET', 'FAST', 'CUTE',
    'WHO', 'WHERE', 'WHY',
    'NOW', 'LATER', 'TOMORROW', 'YESTERDAY', 'MORNING', 'NIGHT',
}


def extract_sign(filename: str) -> str:
    """
    Extract sign name from filename.
    '0004934454947953526-PIG.pose' → 'PIG'
    '00015575668519507424-CANDY 1.pose' → 'CANDY 1'
    """
    basename = filename.split('/')[-1]
    name     = basename.split('-', 1)[-1]
    name     = name.replace('.pose', '').strip()
    return name


def main():
    print("=" * 60)
    print("ASL Citizen Subset Downloader")
    print(f"Target: {len(CONVERSATIONAL_SUBSET)} signs")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 60)
    print()

    # ── Step 1: Get full file list ──────────────────────────
    print("Fetching file list from HuggingFace...")
    all_files = list(list_repo_files(REPO_ID, repo_type=REPO_TYPE))
    pose_files = [f for f in all_files if f.endswith('.pose')]
    print(f"Total .pose files in dataset: {len(pose_files):,}")

    # ── Step 2: Filter to our subset ───────────────────────
    matching = []
    sign_counts = {}

    for f in pose_files:
        sign = extract_sign(f)
        if sign in CONVERSATIONAL_SUBSET:
            matching.append(f)
            sign_counts[sign] = sign_counts.get(sign, 0) + 1

    print(f"Files matching our 67 signs: {len(matching):,}")
    print()

    # Report missing signs
    missing = CONVERSATIONAL_SUBSET - set(sign_counts.keys())
    if missing:
        print(f"Signs NOT in ASL Citizen (will use ISLR only):")
        for s in sorted(missing):
            print(f"  {s}")
        print()

    # ── Step 3: Check already downloaded ───────────────────
    already_done = set()
    for f in matching:
        local_path = OUTPUT_DIR / Path(f).name
        if local_path.exists():
            already_done.add(f)

    to_download = [f for f in matching if f not in already_done]
    print(f"Already downloaded: {len(already_done):,}")
    print(f"To download:        {len(to_download):,}")
    print()

    if not to_download:
        print("All files already downloaded.")
        return

    # ── Step 4: Download ────────────────────────────────────
    print("Starting download...")
    print("(Files are saved flat in data/asl_citizen/ — no subfolders)")
    print()

    failed  = []
    success = 0
    t_start = time.time()

    for i, filepath in enumerate(to_download, 1):
        sign     = extract_sign(filepath)
        filename = Path(filepath).name
        local_path = OUTPUT_DIR / filename

        # Skip if already exists (resumable)
        if local_path.exists():
            success += 1
            continue

        try:
            downloaded = hf_hub_download(
                repo_id    = REPO_ID,
                filename   = filepath,
                repo_type  = REPO_TYPE,
                local_dir  = '/tmp/asl_citizen_cache',
            )

            # Move to flat output directory
            import shutil
            shutil.copy2(downloaded, local_path)

            success += 1

            # Progress report every 50 files
            if i % 50 == 0 or i == len(to_download):
                elapsed  = time.time() - t_start
                rate     = i / elapsed
                eta      = (len(to_download) - i) / rate if rate > 0 else 0
                size_mb  = sum(
                    (OUTPUT_DIR / Path(f).name).stat().st_size
                    for f in matching
                    if (OUTPUT_DIR / Path(f).name).exists()
                ) / 1e6

                print(f"  [{i:>4}/{len(to_download)}] "
                      f"{sign:<15s} | "
                      f"{size_mb:>6.1f} MB | "
                      f"ETA: {eta/60:.1f} min")

        except Exception as e:
            print(f"  FAILED [{i:>4}]: {filename} — {e}")
            failed.append(filepath)
            continue

    # ── Step 5: Summary ─────────────────────────────────────
    print()
    print("=" * 60)
    print("Download Complete")
    print("=" * 60)
    print(f"  Success: {success:,} / {len(to_download):,}")
    print(f"  Failed:  {len(failed):,}")

    total_size = sum(
        f.stat().st_size
        for f in OUTPUT_DIR.iterdir()
        if f.suffix == '.pose'
    )
    print(f"  Total size: {total_size/1e9:.2f} GB")
    print(f"  Output dir: {OUTPUT_DIR}")

    if failed:
        print()
        print("Failed files:")
        for f in failed:
            print(f"  {f}")

    # ── Step 6: Sign count summary ──────────────────────────
    print()
    print("Files per sign:")
    actual_counts = {}
    for f in OUTPUT_DIR.iterdir():
        if f.suffix != '.pose':
            continue
        sign = extract_sign(f.name)
        actual_counts[sign] = actual_counts.get(sign, 0) + 1

    for sign in sorted(actual_counts.keys()):
        print(f"  {sign:<20s}: {actual_counts[sign]:>3d} files")

    print()
    print("Next step: python notebooks/02_etl_pipeline.ipynb")
    print("  → Explore one .pose file")
    print("  → Validate ETL pipeline")
    print("  → Run src/etl_asl_citizen.py")


if __name__ == '__main__':
    main()