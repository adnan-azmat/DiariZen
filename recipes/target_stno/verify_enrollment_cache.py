import argparse
import json
import sys
from pathlib import Path

from diarizen.target_speaker import (
    build_target_only_intervals,
    cache_entry_path,
    load_cached_enrollment,
    load_rttm_segments,
    load_scp,
    load_uem,
    select_full_session_enrollment_intervals,
)


def expected_entries(
    scp_file,
    rttm_file,
    uem_file,
    min_enrollment_duration,
    max_enrollment_duration,
    selection_strategy="all",
    segment_min_duration=0.0,
    max_segments=None,
):
    rec_scp = load_scp(scp_file)
    reco2dur = load_uem(uem_file)
    sessions = load_rttm_segments(rttm_file)
    items = []
    for session_id in sorted(reco2dur):
        if session_id not in rec_scp or session_id not in sessions:
            continue
        for speaker_id in sorted(sessions[session_id]):
            target_only = build_target_only_intervals(sessions[session_id], speaker_id)
            intervals = select_full_session_enrollment_intervals(
                target_only,
                min_duration=min_enrollment_duration,
                max_duration=max_enrollment_duration,
                selection_strategy=selection_strategy,
                segment_min_duration=segment_min_duration,
                max_segments=max_segments,
            )
            if intervals:
                items.append((session_id, speaker_id))
    return items


def main():
    parser = argparse.ArgumentParser(description="Verify target-speaker enrollment cache completeness")
    parser.add_argument("--split", required=True, type=str)
    parser.add_argument("--scp-file", required=True, type=str)
    parser.add_argument("--rttm-file", required=True, type=str)
    parser.add_argument("--uem-file", required=True, type=str)
    parser.add_argument("--cache-dir", required=True, type=str)
    parser.add_argument("--embedding-model", default=None, type=str)
    parser.add_argument("--embedding-aggregation", default=None, choices=["concat", "mean"], type=str)
    parser.add_argument("--min-enrollment-duration", default=1.0, type=float)
    parser.add_argument("--max-enrollment-duration", default=8.0, type=float)
    parser.add_argument("--enrollment-selection", default=None, choices=["all", "longest_first", "topk_longest"])
    parser.add_argument("--segment-min-duration", default=None, type=float)
    parser.add_argument("--max-segments", default=None, type=int)
    parser.add_argument("--l2-normalize-embedding", action="store_true")
    parser.add_argument("--check-cache-options", action="store_true")
    parser.add_argument("--fail-on-missing", action="store_true")
    args = parser.parse_args()

    missing = []
    mismatched = []
    selection_strategy = args.enrollment_selection or "all"
    segment_min_duration = 0.0 if args.segment_min_duration is None else float(args.segment_min_duration)
    expected_options = {}
    if args.check_cache_options:
        expected_options = {
            "min_enrollment_duration": float(args.min_enrollment_duration),
            "max_enrollment_duration": args.max_enrollment_duration,
            "embedding_aggregation": args.embedding_aggregation or "concat",
            "enrollment_selection": selection_strategy,
            "enrollment_segment_min_duration": segment_min_duration,
            "enrollment_max_segments": args.max_segments,
            "l2_normalize_embedding": bool(args.l2_normalize_embedding),
        }
    expected = expected_entries(
        scp_file=args.scp_file,
        rttm_file=args.rttm_file,
        uem_file=args.uem_file,
        min_enrollment_duration=args.min_enrollment_duration,
        max_enrollment_duration=args.max_enrollment_duration,
        selection_strategy=selection_strategy,
        segment_min_duration=segment_min_duration,
        max_segments=args.max_segments,
    )

    for session_id, speaker_id in expected:
        path = cache_entry_path(args.cache_dir, args.split, session_id, speaker_id)
        if not path.exists():
            missing.append({"session_id": session_id, "speaker_id": speaker_id, "path": str(path)})
            continue

        cached = load_cached_enrollment(args.cache_dir, args.split, session_id, speaker_id)
        if args.embedding_model is not None and cached.get("embedding_model") != args.embedding_model:
            mismatched.append(
                {
                    "session_id": session_id,
                    "speaker_id": speaker_id,
                    "field": "embedding_model",
                    "expected": args.embedding_model,
                    "actual": cached.get("embedding_model"),
                }
            )

        cached_options = cached.get("enrollment_options")
        if expected_options and not isinstance(cached_options, dict):
            mismatched.append(
                {
                    "session_id": session_id,
                    "speaker_id": speaker_id,
                    "field": "enrollment_options",
                    "expected": expected_options,
                    "actual": cached_options,
                }
            )
            continue

        if isinstance(cached_options, dict):
            for key, expected_value in expected_options.items():
                actual = cached_options.get(key)
                if actual != expected_value:
                    mismatched.append(
                        {
                            "session_id": session_id,
                            "speaker_id": speaker_id,
                            "field": key,
                            "expected": expected_value,
                            "actual": actual,
                        }
                    )

    report = {
        "split": args.split,
        "expected_entries": len(expected),
        "missing_entries": len(missing),
        "mismatched_entries": len(mismatched),
        "missing": missing,
        "mismatched": mismatched,
    }
    print(json.dumps(report, indent=2))
    if args.fail_on_missing and (missing or mismatched):
        sys.exit(1)


if __name__ == "__main__":
    main()
