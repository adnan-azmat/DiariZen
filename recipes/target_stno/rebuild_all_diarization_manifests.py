from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path


TARGET_ROOT = Path("/home3/adnan/data/diarization_datasets/AllDiairizationDataset")
EXPECTED_DATASETS = (
    "AISHELL4",
    "MLC",
    "AMISDM",
    "MSDWild",
    "AliMeeting",
    "NOTSOFAR",
    "CALLHOME",
    "RAMC",
    "DIHARD3",
    "FisherEnglish16k",
    "SWB1_8k",
    "IEMOCAP",
    "VoxConverse",
)


def run_cmd(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def sync_split(src_root: Path, dst_root: Path, split: str) -> None:
    src_split = src_root / split
    dst_split = dst_root / split
    dst_split.mkdir(parents=True, exist_ok=True)
    for name in ("wav.scp", "rttm", "all.uem"):
        shutil.copy2(src_split / name, dst_split / name)


def detect_dataset(path: str) -> str:
    for name in EXPECTED_DATASETS:
        if f"/{name}/" in path:
            return name
    return "UNKNOWN"


def summarize_split(split_dir: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    wav_scp = split_dir / "wav.scp"
    for raw_line in wav_scp.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t") if "\t" in line else line.split(maxsplit=1)
        if len(parts) < 2:
            continue
        counts[detect_dataset(parts[1])] += 1
    return dict(sorted(counts.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild AllDiairizationDataset manifests and sync them into all_data.")
    parser.add_argument("--target-root", default=TARGET_ROOT.as_posix(), type=str)
    parser.add_argument("--jobs", default=8, type=int)
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    target_root = Path(args.target_root).expanduser().resolve()
    all_root = target_root / "all"
    all_data_root = target_root / "all_data"

    if not args.skip_build:
        run_cmd(
            [
                sys.executable,
                (target_root / "build_all_combo.py").as_posix(),
                "--root",
                target_root.as_posix(),
                "--check-rttm",
            ]
        )
        run_cmd(
            [
                sys.executable,
                (target_root / "build_all_uems.py").as_posix(),
                "--root",
                target_root.as_posix(),
                "--train",
                "--dev",
            ]
        )

    sync_split(all_root, all_data_root, "train")
    sync_split(all_root, all_data_root, "dev")

    train_counts = summarize_split(all_data_root / "train")
    dev_counts = summarize_split(all_data_root / "dev")
    combined_present = set(train_counts) | set(dev_counts)
    missing = [name for name in EXPECTED_DATASETS if name not in combined_present]

    summary = {
        "target_root": target_root.as_posix(),
        "all_data_root": all_data_root.as_posix(),
        "expected_datasets": list(EXPECTED_DATASETS),
        "train_counts": train_counts,
        "dev_counts": dev_counts,
        "missing_from_train_dev_union": missing,
    }
    summary_path = all_data_root / "logs" / "stno_13dataset_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    if missing:
        raise SystemExit(f"Missing datasets from rebuilt train/dev manifests: {missing}")


if __name__ == "__main__":
    main()
