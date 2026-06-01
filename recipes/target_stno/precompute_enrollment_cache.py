import argparse
import json
import math
from pathlib import Path

from diarizen.target_speaker import (
    SpeakerEmbeddingExtractor,
    build_target_only_intervals,
    load_rttm_segments,
    load_scp,
    load_uem,
    save_cached_enrollment,
    select_full_session_enrollment_intervals,
)


def enumerate_items(scp_file, rttm_file, uem_file, min_enrollment_duration, max_enrollment_duration):
    return enumerate_items_with_options(
        scp_file=scp_file,
        rttm_file=rttm_file,
        uem_file=uem_file,
        min_enrollment_duration=min_enrollment_duration,
        max_enrollment_duration=max_enrollment_duration,
    )


def enumerate_items_with_options(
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
            if not intervals:
                continue
            items.append(
                {
                    "session_id": session_id,
                    "speaker_id": speaker_id,
                    "wav_path": rec_scp[session_id],
                    "intervals": intervals,
                }
            )
    return items


def shard_items(items, shard_count, shard_index):
    if shard_count <= 1:
        return items
    return [item for idx, item in enumerate(items) if idx % shard_count == shard_index]


def main():
    parser = argparse.ArgumentParser(description="Precompute target-speaker enrollment cache")
    parser.add_argument("--split", required=True, type=str)
    parser.add_argument("--scp-file", required=True, type=str)
    parser.add_argument("--rttm-file", required=True, type=str)
    parser.add_argument("--uem-file", required=True, type=str)
    parser.add_argument("--cache-dir", required=True, type=str)
    parser.add_argument("--embedding-model", default="pyannote/wespeaker-voxceleb-resnet34-LM", type=str)
    parser.add_argument("--embedding-aggregation", default="concat", choices=["concat", "mean"], type=str)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--sample-rate", default=16000, type=int)
    parser.add_argument("--min-enrollment-duration", default=1.0, type=float)
    parser.add_argument("--max-enrollment-duration", default=8.0, type=float)
    parser.add_argument("--enrollment-selection", default="all", choices=["all", "longest_first", "topk_longest"])
    parser.add_argument("--segment-min-duration", default=0.0, type=float)
    parser.add_argument("--max-segments", default=None, type=int)
    parser.add_argument("--l2-normalize-embedding", action="store_true")
    parser.add_argument("--shard-count", default=1, type=int)
    parser.add_argument("--shard-index", default=0, type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    items = enumerate_items_with_options(
        scp_file=args.scp_file,
        rttm_file=args.rttm_file,
        uem_file=args.uem_file,
        min_enrollment_duration=args.min_enrollment_duration,
        max_enrollment_duration=args.max_enrollment_duration,
        selection_strategy=args.enrollment_selection,
        segment_min_duration=args.segment_min_duration,
        max_segments=args.max_segments,
    )
    shard = shard_items(items, args.shard_count, args.shard_index)
    extractor = SpeakerEmbeddingExtractor(args.embedding_model, device=args.device)
    enrollment_options = {
        "embedding_aggregation": args.embedding_aggregation,
        "enrollment_selection": args.enrollment_selection,
        "enrollment_segment_min_duration": float(args.segment_min_duration),
        "enrollment_max_segments": args.max_segments,
        "l2_normalize_embedding": bool(args.l2_normalize_embedding),
        "min_enrollment_duration": float(args.min_enrollment_duration),
        "max_enrollment_duration": args.max_enrollment_duration,
    }

    cache_dir = Path(args.cache_dir)
    report_dir = cache_dir / "_reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    completed = 0
    skipped = 0
    failures = []

    for item in shard:
        out_path = Path(args.cache_dir) / args.split / item["session_id"] / f'{item["speaker_id"]}.pt'
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            embedding, enrollment_duration = extractor.embed_segments(
                item["wav_path"],
                item["intervals"],
                sample_rate=args.sample_rate,
                aggregation=args.embedding_aggregation,
                l2_normalize=args.l2_normalize_embedding,
            )
            save_cached_enrollment(
                cache_root=args.cache_dir,
                split=args.split,
                session_id=item["session_id"],
                speaker_id=item["speaker_id"],
                embedding=embedding,
                enrollment_duration=enrollment_duration,
                intervals=item["intervals"],
                embedding_model=args.embedding_model,
                sample_rate=args.sample_rate,
                enrollment_options=enrollment_options,
            )
            completed += 1
        except Exception as exc:
            failures.append(
                {
                    "session_id": item["session_id"],
                    "speaker_id": item["speaker_id"],
                    "error": repr(exc),
                }
            )

    report = {
        "split": args.split,
        "shard_count": args.shard_count,
        "shard_index": args.shard_index,
        "assigned_items": len(shard),
        "completed_items": completed,
        "skipped_existing_items": skipped,
        "failed_items": len(failures),
        "enrollment_options": enrollment_options,
        "failures": failures,
    }
    report_path = report_dir / f"{args.split}_shard_{args.shard_index:02d}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
