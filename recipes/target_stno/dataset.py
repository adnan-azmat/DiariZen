from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import soundfile as sf
import torch

from torch.utils.data import Dataset

from diarizen.target_speaker import (
    SpeakerEmbeddingExtractor,
    build_binary_frame_labels,
    build_target_only_intervals,
    cache_entry_path,
    load_cached_enrollment,
    derive_stno_labels,
    estimate_head_pos_weights_from_examples,
    load_rttm_segments,
    load_scp,
    load_uem,
    select_full_session_enrollment_intervals,
    select_enrollment_intervals,
)


def _gen_chunk_indices(init_posi: float, data_len: float, size: float, step: float):
    init_posi = float(init_posi)
    data_len = float(data_len)
    cur_len = data_len - init_posi
    if cur_len < size:
        return
    num_chunks = int((cur_len - size + step) / step)
    for i in range(num_chunks):
        start = init_posi + (i * step)
        yield start, start + size


def _collate_fn(batch):
    keys = ("xs", "enroll", "target", "stno")
    collated = {
        key: torch.stack([sample[key] for sample in batch]).float()
        for key in keys
    }
    collated["metadata"] = [sample["metadata"] for sample in batch]
    return collated


class TargetConditionedSTNODataset(Dataset):
    def __init__(
        self,
        scp_file: str,
        rttm_file: str,
        uem_file: str,
        model_num_frames: int,
        model_rf_duration: float,
        model_rf_step: float,
        chunk_size: float = 5.0,
        chunk_shift: float = 5.0,
        sample_rate: int = 16000,
        embedding_model: Optional[str] = None,
        embedding_device: str = "cpu",
        embedding_aggregation: str = "concat",
        enrollment_selection: str = "all",
        enrollment_segment_min_duration: float = 0.0,
        enrollment_max_segments: Optional[int] = None,
        l2_normalize_embedding: bool = False,
        min_enrollment_duration: float = 1.0,
        max_enrollment_duration: Optional[float] = 8.0,
        include_debug_stno: bool = True,
        precompute_enrollment: bool = True,
        embedding_cache_dir: Optional[str] = None,
        require_cached_enrollment: bool = False,
        cache_split: Optional[str] = None,
    ):
        self.scp_file = scp_file
        self.sample_rate = sample_rate
        self.model_num_frames = model_num_frames
        self.model_rf_duration = model_rf_duration
        self.model_rf_step = model_rf_step
        self.min_enrollment_duration = min_enrollment_duration
        self.max_enrollment_duration = max_enrollment_duration
        self.include_debug_stno = include_debug_stno
        self.precompute_enrollment = precompute_enrollment
        self.embedding_cache_dir = embedding_cache_dir
        self.require_cached_enrollment = require_cached_enrollment
        self.cache_split = cache_split

        self.rec_scp = load_scp(scp_file)
        self.reco2dur = load_uem(uem_file)
        self.sessions = load_rttm_segments(rttm_file)

        self.embedding_model = embedding_model
        self.embedding_device = embedding_device
        self.embedding_aggregation = embedding_aggregation
        self.enrollment_selection = enrollment_selection
        self.enrollment_segment_min_duration = enrollment_segment_min_duration
        self.enrollment_max_segments = enrollment_max_segments
        self.l2_normalize_embedding = l2_normalize_embedding
        self._embedding_extractor: Optional[SpeakerEmbeddingExtractor] = None
        self._speaker_enrollment_cache: Dict[tuple, tuple[torch.Tensor, float]] = {}
        self.skipped_missing_cache_examples = 0

        self.examples = []
        for session, (session_start, session_end) in self.reco2dur.items():
            if session not in self.sessions or session not in self.rec_scp:
                continue
            for chunk_start, chunk_end in _gen_chunk_indices(session_start, session_end, chunk_size, chunk_shift):
                active_speakers = []
                for speaker, intervals in self.sessions[session].items():
                    for start, end in intervals:
                        if start < chunk_end and end > chunk_start:
                            active_speakers.append(speaker)
                            break

                for target_speaker in sorted(set(active_speakers)):
                    target_only = build_target_only_intervals(self.sessions[session], target_speaker)
                    if embedding_cache_dir is not None:
                        enrollment_intervals = select_full_session_enrollment_intervals(
                            target_only,
                            min_duration=min_enrollment_duration,
                            max_duration=max_enrollment_duration,
                            selection_strategy=self.enrollment_selection,
                            segment_min_duration=self.enrollment_segment_min_duration,
                            max_segments=self.enrollment_max_segments,
                        )
                    elif precompute_enrollment:
                        enrollment_intervals = select_enrollment_intervals(
                            target_only,
                            chunk_region=(session_start, session_start),
                            min_duration=min_enrollment_duration,
                            max_duration=max_enrollment_duration,
                            selection_strategy=self.enrollment_selection,
                            segment_min_duration=self.enrollment_segment_min_duration,
                            max_segments=self.enrollment_max_segments,
                        )
                    else:
                        enrollment_intervals = select_enrollment_intervals(
                            target_only,
                            chunk_region=(chunk_start, chunk_end),
                            min_duration=min_enrollment_duration,
                            max_duration=max_enrollment_duration,
                            selection_strategy=self.enrollment_selection,
                            segment_min_duration=self.enrollment_segment_min_duration,
                            max_segments=self.enrollment_max_segments,
                        )
                    if not enrollment_intervals:
                        continue
                    if self.embedding_cache_dir is not None and self.require_cached_enrollment:
                        split = self.cache_split or Path(self.scp_file).parent.name
                        cached_path = cache_entry_path(self.embedding_cache_dir, split, session, target_speaker)
                        if not cached_path.exists():
                            self.skipped_missing_cache_examples += 1
                            continue
                    self.examples.append(
                        {
                            "session": session,
                            "wav_path": self.rec_scp[session],
                            "chunk_start": chunk_start,
                            "chunk_end": chunk_end,
                            "target_speaker": target_speaker,
                            "enrollment_intervals": enrollment_intervals,
                        }
                    )

        if self.embedding_cache_dir is None and self.precompute_enrollment and self.embedding_model is not None:
            for example in self.examples:
                key = (example["session"], example["target_speaker"])
                if key in self._speaker_enrollment_cache:
                    continue
                enroll, enrollment_duration = self.embedding_extractor.embed_segments(
                    example["wav_path"],
                    example["enrollment_intervals"],
                    sample_rate=self.sample_rate,
                    aggregation=self.embedding_aggregation,
                    l2_normalize=self.l2_normalize_embedding,
                )
                self._speaker_enrollment_cache[key] = (enroll, enrollment_duration)

    @property
    def embedding_extractor(self) -> SpeakerEmbeddingExtractor:
        if self.embedding_model is None:
            raise ValueError("`embedding_model` must be provided for target-conditioned training.")
        if self._embedding_extractor is None:
            self._embedding_extractor = SpeakerEmbeddingExtractor(
                embedding_model=self.embedding_model,
                device=self.embedding_device,
            )
        return self._embedding_extractor

    def estimate_pos_weights(self) -> Dict[str, float]:
        return estimate_head_pos_weights_from_examples(
            self.examples,
            sessions=self.sessions,
            num_frames=self.model_num_frames,
            frame_duration=self.model_rf_duration,
            frame_step=self.model_rf_step,
        )

    @property
    def enrollment_options(self) -> Dict[str, object]:
        return {
            "embedding_aggregation": self.embedding_aggregation,
            "enrollment_selection": self.enrollment_selection,
            "enrollment_segment_min_duration": float(self.enrollment_segment_min_duration),
            "enrollment_max_segments": self.enrollment_max_segments,
            "l2_normalize_embedding": bool(self.l2_normalize_embedding),
            "min_enrollment_duration": float(self.min_enrollment_duration),
            "max_enrollment_duration": self.max_enrollment_duration,
        }

    def validate_cached_enrollment(self, cached: Dict[str, object], session_id: str, speaker_id: str) -> None:
        cached_model = cached.get("embedding_model")
        if self.embedding_model is not None and cached_model not in {None, self.embedding_model}:
            raise ValueError(
                f"Cached enrollment model mismatch for {session_id}/{speaker_id}: "
                f"{cached_model} != {self.embedding_model}"
            )

        cached_options = cached.get("enrollment_options")
        if not isinstance(cached_options, dict):
            return

        for key, expected in self.enrollment_options.items():
            actual = cached_options.get(key)
            if actual != expected:
                raise ValueError(
                    f"Cached enrollment option mismatch for {session_id}/{speaker_id}: "
                    f"{key}={actual!r} != {expected!r}"
                )

    def extract_waveform(self, path: str, start: float, end: float) -> np.ndarray:
        start_sample = int(round(start * self.sample_rate))
        end_sample = int(round(end * self.sample_rate))
        waveform, loaded_sr = sf.read(path, start=start_sample, stop=end_sample, always_2d=True)
        if loaded_sr != self.sample_rate:
            raise ValueError(f"Unexpected sample rate {loaded_sr} for {path}.")
        return waveform.T[:1]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        example = self.examples[idx]
        xs = torch.from_numpy(
            self.extract_waveform(example["wav_path"], example["chunk_start"], example["chunk_end"])
        ).float()

        target = build_binary_frame_labels(
            self.sessions[example["session"]],
            example["target_speaker"],
            (example["chunk_start"], example["chunk_end"]),
            num_frames=self.model_num_frames,
            frame_duration=self.model_rf_duration,
            frame_step=self.model_rf_step,
        ).float()

        if self.embedding_cache_dir is not None:
            try:
                cached = load_cached_enrollment(
                    cache_root=self.embedding_cache_dir,
                    split=self.cache_split or Path(self.scp_file).parent.name,
                    session_id=example["session"],
                    speaker_id=example["target_speaker"],
                )
                self.validate_cached_enrollment(
                    cached,
                    session_id=example["session"],
                    speaker_id=example["target_speaker"],
                )
                enroll = cached["embedding"].float()
                enrollment_duration = float(cached["enrollment_duration"])
            except FileNotFoundError:
                if self.require_cached_enrollment:
                    raise
                enroll, enrollment_duration = self.embedding_extractor.embed_segments(
                    example["wav_path"],
                    example["enrollment_intervals"],
                    sample_rate=self.sample_rate,
                    aggregation=self.embedding_aggregation,
                    l2_normalize=self.l2_normalize_embedding,
                )
        elif self.precompute_enrollment:
            enroll, enrollment_duration = self._speaker_enrollment_cache[
                (example["session"], example["target_speaker"])
            ]
        else:
            enroll, enrollment_duration = self.embedding_extractor.embed_segments(
                example["wav_path"],
                example["enrollment_intervals"],
                sample_rate=self.sample_rate,
                aggregation=self.embedding_aggregation,
                l2_normalize=self.l2_normalize_embedding,
            )

        sample = {
            "xs": xs,
            "enroll": enroll,
            "target": target,
            "stno": derive_stno_labels(target) if self.include_debug_stno else torch.zeros(target.shape[0], 4),
            "metadata": {
                "session_id": example["session"],
                "target_speaker_id": example["target_speaker"],
                "chunk_start": example["chunk_start"],
                "chunk_end": example["chunk_end"],
                "enrollment_duration": enrollment_duration,
            },
        }
        return sample
