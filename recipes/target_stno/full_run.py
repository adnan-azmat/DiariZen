from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter, OrderedDict
from dataclasses import asdict
from pathlib import Path

import toml

from run_specs import RUN_SPECS, RunSpec


RECIPE_DIR = Path(__file__).resolve().parent
REPO_ROOT = RECIPE_DIR.parents[1]
BASE_CONFIG_PATH = RECIPE_DIR / "conf" / "wavlm_target_stno_full.toml"
DATA_ROOT = Path("/home3/adnan/data/diarization_datasets/AllDiairizationDataset/all_data")
FULL_RUN_ROOT = RECIPE_DIR / "full_runs"
GENERATED_CONFIG_ROOT = FULL_RUN_ROOT / "generated_configs"
REPORT_ROOT = FULL_RUN_ROOT / "reports"
DEFAULT_CACHE_ROOT = Path(
    "/home3/adnan/data/diarization_datasets/AllDiairizationDataset/cache/target_stno_full_runs"
)
DEFAULT_EXP_ROOT = RECIPE_DIR / "exp_full"
SMOKE_ROOT = FULL_RUN_ROOT / "smoke_subsets"
SMOKE_DATASETS = (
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


def run_key(spec: RunSpec, run_label: str | None = None) -> str:
    return spec.name if not run_label else f"{spec.name}_{run_label}"


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    existing_pythonpath = merged_env.get("PYTHONPATH")
    repo_pythonpath = REPO_ROOT.as_posix()
    merged_env["PYTHONPATH"] = (
        f"{repo_pythonpath}:{existing_pythonpath}" if existing_pythonpath else repo_pythonpath
    )
    subprocess.run(cmd, cwd=RECIPE_DIR, check=True, env=merged_env)


def full_manifest_paths() -> dict[str, dict[str, Path]]:
    return {
        split: {
            "scp": DATA_ROOT / split / "wav.scp",
            "rttm": DATA_ROOT / split / "rttm",
            "uem": DATA_ROOT / split / "all.uem",
        }
        for split in ("train", "dev")
    }


def subset_manifest_paths(root: Path) -> dict[str, dict[str, Path]]:
    return {
        split: {
            "scp": root / split / "wav.scp",
            "rttm": root / split / "rttm",
            "uem": root / split / "all.uem",
        }
        for split in ("train", "dev")
    }


def detect_dataset_from_path(path: str) -> str:
    for dataset in SMOKE_DATASETS:
        if f"/{dataset}/" in path:
            return dataset
    return "UNKNOWN"


def _filter_rttm_for_sessions(rttm_path: Path, session_ids: set[str]) -> str:
    kept = []
    for line in rttm_path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] in session_ids:
            kept.append(line)
    return "\n".join(kept) + ("\n" if kept else "")


def build_smoke_manifests(run_id: str, max_sessions_per_dataset: int) -> dict[str, dict[str, Path]]:
    smoke_root = SMOKE_ROOT / run_id
    smoke_root.mkdir(parents=True, exist_ok=True)
    source_manifests = full_manifest_paths()

    for split in ("train", "dev"):
        source_scp = source_manifests[split]["scp"]
        source_uem = source_manifests[split]["uem"]
        source_rttm = source_manifests[split]["rttm"]
        split_dir = smoke_root / split
        split_dir.mkdir(parents=True, exist_ok=True)

        selected_lines = []
        selected_sessions: "OrderedDict[str, None]" = OrderedDict()
        selected_per_dataset: Counter[str] = Counter()
        for raw_line in source_scp.read_text().splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split("\t") if "\t" in line else line.split(maxsplit=1)
            if len(parts) < 2:
                continue
            session_id = parts[0]
            dataset = detect_dataset_from_path(parts[1])
            if session_id not in selected_sessions and selected_per_dataset[dataset] >= max_sessions_per_dataset:
                continue
            if session_id not in selected_sessions:
                selected_per_dataset[dataset] += 1
            selected_sessions.setdefault(session_id, None)
            selected_lines.append(f"{session_id}\t{parts[1]}")

        session_ids = set(selected_sessions.keys())
        (split_dir / "wav.scp").write_text("\n".join(selected_lines) + ("\n" if selected_lines else ""))
        (split_dir / "all.uem").write_text(
            "\n".join(
                line for line in source_uem.read_text().splitlines() if line.split() and line.split()[0] in session_ids
            )
            + ("\n" if session_ids else "")
        )
        (split_dir / "rttm").write_text(_filter_rttm_for_sessions(source_rttm, session_ids))

    return subset_manifest_paths(smoke_root)


def build_config(
    spec: RunSpec,
    cache_dir: Path,
    save_dir: Path,
    manifests: dict[str, dict[str, Path]] | None = None,
    smoke_max_steps: int | None = None,
    smoke_max_epochs: int | None = None,
) -> dict:
    config = toml.load(BASE_CONFIG_PATH.as_posix())
    manifests = manifests or full_manifest_paths()

    config["meta"]["save_dir"] = save_dir.as_posix()
    config["model"]["args"]["enrollment_dim"] = spec.enrollment_dim
    config["model"]["args"]["wavlm_src"] = spec.wavlm_src
    config["model"]["args"]["wavlm_layer_num"] = spec.wavlm_layer_num
    config["model"]["args"]["wavlm_feat_dim"] = spec.wavlm_feat_dim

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

    if smoke_max_steps is not None:
        trainer_args = config["trainer"]["args"]
        trainer_args["max_steps"] = int(smoke_max_steps)
        trainer_args["max_epochs"] = int(smoke_max_epochs or 1)
        trainer_args["max_patience"] = 1
        trainer_args["max_num_checkpoints"] = 2
        trainer_args["validation_interval"] = 1

    return config


def write_generated_config(run_id: str, config: dict) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    config_dir = GENERATED_CONFIG_ROOT / run_id
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{run_id}_full_{timestamp}.toml"
    with open(config_path, "w") as handle:
        toml.dump(config, handle)
    return config_path


def get_cache_dir(spec: RunSpec, cache_root: Path, run_label: str | None = None) -> Path:
    return cache_root / run_key(spec, run_label)


def get_save_dir(spec: RunSpec, exp_root: Path, run_label: str | None = None) -> Path:
    return exp_root / run_key(spec, run_label)


def get_report_path(spec: RunSpec, run_label: str | None = None) -> Path:
    return REPORT_ROOT / f"{run_key(spec, run_label)}.json"


def resolve_resume_config(run_id: str, save_dir: Path) -> Path:
    config_dir = GENERATED_CONFIG_ROOT / run_id
    if not config_dir.exists():
        raise FileNotFoundError(f"No generated config directory found for resume: {config_dir.as_posix()}")

    candidates = sorted(config_dir.glob(f"{run_id}_full_*.toml"), reverse=True)
    for config_path in candidates:
        checkpoints_dir = save_dir / config_path.stem / "checkpoints"
        if any(checkpoints_dir.glob("epoch_" + ("[0-9]" * 4))):
            return config_path

    raise FileNotFoundError(
        f"No resumable config found for {run_id} under {config_dir.as_posix()} with checkpoints in {save_dir.as_posix()}."
    )


def _precompute_command(
    split: str,
    spec: RunSpec,
    manifests: dict[str, Path],
    cache_dir: Path,
    device: str,
    shard_count: int,
    shard_index: int,
    overwrite: bool,
) -> list[str]:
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
        "--shard-count",
        str(shard_count),
        "--shard-index",
        str(shard_index),
    ]
    if spec.enrollment_max_segments is not None:
        cmd.extend(["--max-segments", str(spec.enrollment_max_segments)])
    if spec.l2_normalize_embedding:
        cmd.append("--l2-normalize-embedding")
    if overwrite:
        cmd.append("--overwrite")
    return cmd


def _verify_command(split: str, spec: RunSpec, manifests: dict[str, Path], cache_dir: Path) -> list[str]:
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
    ]
    if spec.enrollment_max_segments is not None:
        cmd.extend(["--max-segments", str(spec.enrollment_max_segments)])
    if spec.l2_normalize_embedding:
        cmd.append("--l2-normalize-embedding")
    return cmd


def run_precompute(
    spec: RunSpec,
    cache_dir: Path,
    gpu_ids: list[str],
    overwrite: bool,
    manifests: dict[str, dict[str, Path]] | None = None,
) -> None:
    manifests = manifests or full_manifest_paths()
    cache_dir.mkdir(parents=True, exist_ok=True)

    workers = gpu_ids or ["0"]
    for split in ("train", "dev"):
        processes: list[tuple[subprocess.Popen[bytes], list[str]]] = []
        for shard_index, gpu_id in enumerate(workers):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            cmd = _precompute_command(
                split=split,
                spec=spec,
                manifests=manifests[split],
                cache_dir=cache_dir,
                device="cuda",
                shard_count=len(workers),
                shard_index=shard_index,
                overwrite=overwrite,
            )
            print(f"$ CUDA_VISIBLE_DEVICES={gpu_id} {' '.join(cmd)}", flush=True)
            repo_pythonpath = REPO_ROOT.as_posix()
            env["PYTHONPATH"] = f"{repo_pythonpath}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else repo_pythonpath
            processes.append((subprocess.Popen(cmd, cwd=RECIPE_DIR, env=env), cmd))

        failures = []
        for process, cmd in processes:
            return_code = process.wait()
            if return_code != 0:
                failures.append((return_code, cmd))
        if failures:
            failed = "\n".join(f"rc={return_code}: {' '.join(cmd)}" for return_code, cmd in failures)
            raise subprocess.CalledProcessError(failures[0][0], failures[0][1], output=failed)


def run_verify(spec: RunSpec, cache_dir: Path, manifests: dict[str, dict[str, Path]] | None = None) -> None:
    manifests = manifests or full_manifest_paths()
    for split in ("train", "dev"):
        run_cmd(_verify_command(split, spec, manifests[split], cache_dir))


def run_training(config_path: Path, gpu_ids: list[str], resume: bool = False) -> None:
    visible = ",".join(gpu_ids) if gpu_ids else os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = visible
    process_count = len(gpu_ids) if gpu_ids else max(1, len(visible.split(",")))
    cmd = [
        "accelerate",
        "launch",
        "--num_processes",
        str(process_count),
        "--mixed_precision=bf16",
        "run_dual_opt.py",
        "-C",
        config_path.as_posix(),
        "-M",
        "train",
    ]
    if resume:
        cmd.append("-R")
    run_cmd(cmd, env=env)


def prepare_run(
    spec: RunSpec,
    cache_root: Path,
    exp_root: Path,
    resume: bool = False,
    run_label: str | None = None,
    cache_label: str | None = None,
    manifests: dict[str, dict[str, Path]] | None = None,
    smoke_max_steps: int | None = None,
    smoke_max_epochs: int | None = None,
) -> tuple[Path, Path, Path]:
    run_id = run_key(spec, run_label)
    cache_dir = get_cache_dir(spec, cache_root, cache_label if cache_label is not None else run_label)
    save_dir = get_save_dir(spec, exp_root, run_label)
    if resume:
        config_path = resolve_resume_config(run_id, save_dir=save_dir)
        return config_path, cache_dir, save_dir

    save_dir.mkdir(parents=True, exist_ok=True)
    config = build_config(
        spec,
        cache_dir=cache_dir,
        save_dir=save_dir,
        manifests=manifests,
        smoke_max_steps=smoke_max_steps,
        smoke_max_epochs=smoke_max_epochs,
    )
    config_path = write_generated_config(run_id, config=config)
    return config_path, cache_dir, save_dir


def run_job(
    spec: RunSpec,
    cache_root: Path,
    exp_root: Path,
    gpu_ids: list[str],
    overwrite: bool,
    resume: bool = False,
    skip_precompute: bool = False,
    skip_verify: bool = False,
    run_label: str | None = None,
    cache_label: str | None = None,
    manifests: dict[str, dict[str, Path]] | None = None,
    smoke_max_steps: int | None = None,
    smoke_max_epochs: int | None = None,
) -> Path:
    config_path, cache_dir, save_dir = prepare_run(
        spec,
        cache_root=cache_root,
        exp_root=exp_root,
        resume=resume,
        run_label=run_label,
        cache_label=cache_label,
        manifests=manifests,
        smoke_max_steps=smoke_max_steps,
        smoke_max_epochs=smoke_max_epochs,
    )
    if not skip_precompute:
        run_precompute(spec, cache_dir=cache_dir, gpu_ids=gpu_ids, overwrite=overwrite, manifests=manifests)
    if not skip_verify:
        run_verify(spec, cache_dir=cache_dir, manifests=manifests)
    run_training(config_path, gpu_ids=gpu_ids, resume=resume)

    report = {
        "run": spec.name,
        "run_key": run_key(spec, run_label),
        "config_path": config_path.as_posix(),
        "cache_dir": cache_dir.as_posix(),
        "save_dir": save_dir.as_posix(),
        "gpu_ids": gpu_ids,
        "resume": resume,
        "skip_precompute": skip_precompute,
        "skip_verify": skip_verify,
        "spec": asdict(spec),
    }
    report_path = get_report_path(spec, run_label)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return config_path


def parse_gpu_ids(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [gpu_id.strip() for gpu_id in raw.split(",") if gpu_id.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and run full-data target-STNO jobs.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-runs", help="List available full-data runs.")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--run", required=True, choices=sorted(RUN_SPECS))
    common.add_argument("--cache-root", default=DEFAULT_CACHE_ROOT.as_posix(), type=str)
    common.add_argument("--exp-root", default=DEFAULT_EXP_ROOT.as_posix(), type=str)
    common.add_argument("--run-label", default=None, type=str)
    common.add_argument("--cache-label", default=None, type=str)

    prepare_parser = subparsers.add_parser("prepare", parents=[common], help="Prepare a full-data config.")

    run_parser = subparsers.add_parser(
        "run",
        parents=[common],
        help="Precompute, verify, and train a full-data run.",
    )
    run_parser.add_argument("--gpu-ids", default=os.environ.get("STNO_GPU_IDS", None), type=str)
    run_parser.add_argument("--overwrite-cache", action="store_true")
    run_parser.add_argument("--resume", action="store_true")
    run_parser.add_argument("--skip-precompute", action="store_true")
    run_parser.add_argument("--skip-verify", action="store_true")

    smoke_parser = subparsers.add_parser(
        "smoke",
        parents=[common],
        help="Run a small smoke precompute/verify/train job on subsets of the real all_data manifests.",
    )
    smoke_parser.add_argument("--gpu-ids", default=os.environ.get("STNO_GPU_IDS", None), type=str)
    smoke_parser.add_argument("--overwrite-cache", action="store_true")
    smoke_parser.add_argument("--resume", action="store_true")
    smoke_parser.add_argument("--skip-precompute", action="store_true")
    smoke_parser.add_argument("--skip-verify", action="store_true")
    smoke_parser.add_argument("--max-sessions-per-dataset", default=2, type=int)
    smoke_parser.add_argument("--max-steps", default=8, type=int)
    smoke_parser.add_argument("--max-epochs", default=1, type=int)

    args = parser.parse_args()

    if args.command == "list-runs":
        print(json.dumps(sorted(RUN_SPECS), indent=2))
        return

    spec = RUN_SPECS[args.run]
    cache_root = Path(args.cache_root)
    exp_root = Path(args.exp_root)

    if args.command == "prepare":
        config_path, cache_dir, save_dir = prepare_run(
            spec,
            cache_root=cache_root,
            exp_root=exp_root,
            run_label=args.run_label,
            cache_label=args.cache_label,
        )
        print(
            json.dumps(
                {
                    "run": spec.name,
                    "run_key": run_key(spec, args.run_label),
                    "cache_key": run_key(spec, args.cache_label)
                    if args.cache_label is not None
                    else run_key(spec, args.run_label),
                    "config_path": config_path.as_posix(),
                    "cache_dir": cache_dir.as_posix(),
                    "save_dir": save_dir.as_posix(),
                    "spec": asdict(spec),
                },
                indent=2,
            )
        )
        return

    gpu_ids = parse_gpu_ids(args.gpu_ids)
    if not gpu_ids:
        gpu_ids = ["0"]
    if args.command == "smoke":
        manifests = build_smoke_manifests(
            run_id=run_key(spec, args.run_label or "smoke"),
            max_sessions_per_dataset=args.max_sessions_per_dataset,
        )
        run_job(
            spec,
            cache_root=cache_root,
            exp_root=exp_root,
            gpu_ids=gpu_ids,
            overwrite=args.overwrite_cache,
            resume=args.resume,
            skip_precompute=args.skip_precompute,
            skip_verify=args.skip_verify,
            run_label=args.run_label or "smoke",
            cache_label=args.cache_label,
            manifests=manifests,
            smoke_max_steps=args.max_steps,
            smoke_max_epochs=args.max_epochs,
        )
        return

    run_job(
        spec,
        cache_root=cache_root,
        exp_root=exp_root,
        gpu_ids=gpu_ids,
        overwrite=args.overwrite_cache,
        resume=args.resume,
        skip_precompute=args.skip_precompute,
        skip_verify=args.skip_verify,
        run_label=args.run_label,
        cache_label=args.cache_label,
    )


if __name__ == "__main__":
    main()
