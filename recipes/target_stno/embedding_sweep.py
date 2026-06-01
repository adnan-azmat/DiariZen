from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import toml

from run_specs import RUN_SPECS, RunSpec


RECIPE_DIR = Path(__file__).resolve().parent
TMP_10PCT_DIR = RECIPE_DIR / "tmp_10pct"
BASE_CONFIG_PATH = TMP_10PCT_DIR / "wavlm_target_stno_10pct.toml"
SWEEP_ROOT = TMP_10PCT_DIR / "embedding_sweep"
SMOKE_ROOT = SWEEP_ROOT / "smoke_subset"
GENERATED_CONFIG_ROOT = SWEEP_ROOT / "generated_configs"
SMOKE_SESSION_LIMITS = {"train": 4, "dev": 4}

def run_cmd(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=RECIPE_DIR, check=True)


def ensure_smoke_manifests() -> Dict[str, Dict[str, Path]]:
    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
    manifests: Dict[str, Dict[str, Path]] = {}
    for split, session_limit in SMOKE_SESSION_LIMITS.items():
        source_wav = TMP_10PCT_DIR / f"{split}.wav.scp"
        source_rttm = TMP_10PCT_DIR / f"{split}.rttm"
        source_uem = TMP_10PCT_DIR / f"{split}.all.uem"

        wav_lines = source_wav.read_text().splitlines()
        selected_sessions = [line.split(None, 1)[0] for line in wav_lines[:session_limit]]
        selected_set = set(selected_sessions)

        split_dir = SMOKE_ROOT / split
        split_dir.mkdir(parents=True, exist_ok=True)
        wav_path = split_dir / "wav.scp"
        rttm_path = split_dir / "rttm"
        uem_path = split_dir / "all.uem"

        wav_path.write_text("\n".join(line for line in wav_lines if line.split(None, 1)[0] in selected_set) + "\n")
        uem_path.write_text(
            "\n".join(
                line for line in source_uem.read_text().splitlines() if line.split()[0] in selected_set
            )
            + "\n"
        )
        rttm_path.write_text(
            "\n".join(
                line for line in source_rttm.read_text().splitlines() if line.split()[1] in selected_set
            )
            + "\n"
        )
        manifests[split] = {"scp": wav_path, "rttm": rttm_path, "uem": uem_path}
    return manifests


def get_manifest_paths(mode: str) -> Dict[str, Dict[str, Path]]:
    if mode == "smoke":
        return ensure_smoke_manifests()
    return {
        split: {
            "scp": TMP_10PCT_DIR / f"{split}.wav.scp",
            "rttm": TMP_10PCT_DIR / f"{split}.rttm",
            "uem": TMP_10PCT_DIR / f"{split}.all.uem",
        }
        for split in ("train", "dev")
    }


def build_config(spec: RunSpec, mode: str, cache_dir: Path) -> dict:
    config = toml.load(BASE_CONFIG_PATH.as_posix())
    manifests = get_manifest_paths(mode)

    config["meta"]["save_dir"] = (SWEEP_ROOT / ("smoke_exp" if mode == "smoke" else "exp")).as_posix()
    config["model"]["args"]["enrollment_dim"] = spec.enrollment_dim

    for split, section_name in (("train", "train_dataset"), ("dev", "validate_dataset")):
        dataset_args = config[section_name]["args"]
        dataset_args["scp_file"] = manifests[split]["scp"].as_posix()
        dataset_args["rttm_file"] = manifests[split]["rttm"].as_posix()
        dataset_args["uem_file"] = manifests[split]["uem"].as_posix()
        dataset_args["embedding_model"] = spec.embedding_model
        dataset_args["embedding_aggregation"] = spec.embedding_aggregation
        dataset_args["enrollment_selection"] = spec.enrollment_selection
        dataset_args["enrollment_segment_min_duration"] = spec.enrollment_segment_min_duration
        dataset_args["enrollment_max_segments"] = spec.enrollment_max_segments
        dataset_args["l2_normalize_embedding"] = spec.l2_normalize_embedding
        dataset_args["min_enrollment_duration"] = spec.min_enrollment_duration
        dataset_args["max_enrollment_duration"] = spec.max_enrollment_duration
        dataset_args["embedding_cache_dir"] = cache_dir.as_posix()
        dataset_args["require_cached_enrollment"] = True
        dataset_args["cache_split"] = split
        dataset_args["precompute_enrollment"] = False

    if mode == "smoke":
        trainer_args = config["trainer"]["args"]
        trainer_args["max_epochs"] = 1
        trainer_args["max_steps"] = 8
        trainer_args["max_patience"] = 1
        trainer_args["max_num_checkpoints"] = 2
        trainer_args["validation_interval"] = 1
        config["train_dataset"]["dataloader"]["batch_size"] = 32
        config["validate_dataset"]["dataloader"]["batch_size"] = 16
    else:
        config["trainer"]["args"].pop("max_steps", None)

    return config


def write_generated_config(spec: RunSpec, mode: str, config: dict) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    config_dir = GENERATED_CONFIG_ROOT / mode / spec.name
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{spec.name}_{mode}_{timestamp}.toml"
    with open(config_path, "w") as handle:
        toml.dump(config, handle)
    return config_path


def get_cache_dir(spec: RunSpec, mode: str) -> Path:
    return SWEEP_ROOT / ("smoke_cache" if mode == "smoke" else "cache") / spec.name


def get_report_path(spec: RunSpec, mode: str) -> Path:
    return SWEEP_ROOT / "reports" / mode / f"{spec.name}.json"


def run_precompute(split: str, spec: RunSpec, manifests: Dict[str, Path], cache_dir: Path, device: str) -> None:
    cmd = [
        sys.executable,
        "precompute_enrollment_cache.py",
        "--split",
        split,
        "--scp-file",
        manifests["scp"].as_posix(),
        "--rttm-file",
        manifests["rttm"].as_posix(),
        "--uem-file",
        manifests["uem"].as_posix(),
        "--cache-dir",
        cache_dir.as_posix(),
        "--embedding-model",
        spec.embedding_model,
        "--embedding-aggregation",
        spec.embedding_aggregation,
        "--device",
        device,
        "--sample-rate",
        "16000",
        "--min-enrollment-duration",
        str(spec.min_enrollment_duration),
        "--max-enrollment-duration",
        str(spec.max_enrollment_duration),
        "--enrollment-selection",
        spec.enrollment_selection,
        "--segment-min-duration",
        str(spec.enrollment_segment_min_duration),
        "--overwrite",
    ]
    if spec.enrollment_max_segments is not None:
        cmd.extend(["--max-segments", str(spec.enrollment_max_segments)])
    if spec.l2_normalize_embedding:
        cmd.append("--l2-normalize-embedding")
    run_cmd(cmd)


def run_verify(split: str, spec: RunSpec, manifests: Dict[str, Path], cache_dir: Path) -> None:
    cmd = [
        sys.executable,
        "verify_enrollment_cache.py",
        "--split",
        split,
        "--scp-file",
        manifests["scp"].as_posix(),
        "--rttm-file",
        manifests["rttm"].as_posix(),
        "--uem-file",
        manifests["uem"].as_posix(),
        "--cache-dir",
        cache_dir.as_posix(),
        "--embedding-model",
        spec.embedding_model,
        "--embedding-aggregation",
        spec.embedding_aggregation,
        "--min-enrollment-duration",
        str(spec.min_enrollment_duration),
        "--max-enrollment-duration",
        str(spec.max_enrollment_duration),
        "--enrollment-selection",
        spec.enrollment_selection,
        "--segment-min-duration",
        str(spec.enrollment_segment_min_duration),
        "--check-cache-options",
        "--fail-on-missing",
    ]
    if spec.enrollment_max_segments is not None:
        cmd.extend(["--max-segments", str(spec.enrollment_max_segments)])
    if spec.l2_normalize_embedding:
        cmd.append("--l2-normalize-embedding")
    run_cmd(cmd)


def run_training(config_path: Path) -> None:
    run_cmd([sys.executable, "run_dual_opt.py", "-C", config_path.as_posix(), "-M", "train"])


def prepare_run(spec: RunSpec, mode: str) -> tuple[Path, Path]:
    cache_dir = get_cache_dir(spec, mode)
    cache_dir.mkdir(parents=True, exist_ok=True)
    config = build_config(spec, mode=mode, cache_dir=cache_dir)
    config_path = write_generated_config(spec, mode=mode, config=config)
    return config_path, cache_dir


def run_job(spec: RunSpec, mode: str, device: str) -> Path:
    manifests = get_manifest_paths(mode)
    config_path, cache_dir = prepare_run(spec, mode)

    for split in ("train", "dev"):
        run_precompute(split, spec, manifests[split], cache_dir, device=device)
    for split in ("train", "dev"):
        run_verify(split, spec, manifests[split], cache_dir)

    run_training(config_path)

    report = {
        "run": spec.name,
        "mode": mode,
        "config_path": config_path.as_posix(),
        "cache_dir": cache_dir.as_posix(),
        "spec": asdict(spec),
    }
    report_path = get_report_path(spec, mode)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return config_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and run 10% target-STNO embedding sweep jobs.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-runs", help="List available embedding sweep runs.")

    prepare_parser = subparsers.add_parser("prepare", help="Prepare manifests/config for a run.")
    prepare_parser.add_argument("--run", required=True, choices=sorted(RUN_SPECS))
    prepare_parser.add_argument("--mode", required=True, choices=["smoke", "full"])

    run_parser = subparsers.add_parser("run", help="Run cache precompute, verify, and train for one run.")
    run_parser.add_argument("--run", required=True, choices=sorted(RUN_SPECS))
    run_parser.add_argument("--mode", required=True, choices=["smoke", "full"])
    run_parser.add_argument("--device", default="cuda", type=str)

    args = parser.parse_args()

    if args.command == "list-runs":
        print(json.dumps(sorted(RUN_SPECS), indent=2))
        return

    spec = RUN_SPECS[args.run]
    if args.command == "prepare":
        config_path, cache_dir = prepare_run(spec, mode=args.mode)
        print(
            json.dumps(
                {
                    "run": spec.name,
                    "mode": args.mode,
                    "config_path": config_path.as_posix(),
                    "cache_dir": cache_dir.as_posix(),
                    "spec": asdict(spec),
                },
                indent=2,
            )
        )
        return

    run_job(spec, mode=args.mode, device=args.device)


if __name__ == "__main__":
    main()
