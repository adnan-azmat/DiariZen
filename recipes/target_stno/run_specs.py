from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RunSpec:
    name: str
    embedding_model: str
    enrollment_dim: int
    min_enrollment_duration: float
    max_enrollment_duration: float
    wavlm_src: str = "wavlm_base"
    wavlm_layer_num: int = 13
    wavlm_feat_dim: int = 768
    embedding_aggregation: str = "concat"
    enrollment_selection: str = "all"
    enrollment_segment_min_duration: float = 0.0
    enrollment_max_segments: int | None = None
    l2_normalize_embedding: bool = False


RUN_SPECS: dict[str, RunSpec] = {
    "run01_wespeaker_concat_1to8": RunSpec(
        name="run01_wespeaker_concat_1to8",
        embedding_model="pyannote/wespeaker-voxceleb-resnet34-LM",
        enrollment_dim=256,
        min_enrollment_duration=1.0,
        max_enrollment_duration=8.0,
    ),
    "run02_wespeaker_concat_5to12": RunSpec(
        name="run02_wespeaker_concat_5to12",
        embedding_model="pyannote/wespeaker-voxceleb-resnet34-LM",
        enrollment_dim=256,
        min_enrollment_duration=5.0,
        max_enrollment_duration=12.0,
        enrollment_selection="longest_first",
    ),
    "run03_ecapa_concat_1to8": RunSpec(
        name="run03_ecapa_concat_1to8",
        embedding_model="speechbrain/spkrec-ecapa-voxceleb",
        enrollment_dim=192,
        min_enrollment_duration=1.0,
        max_enrollment_duration=8.0,
    ),
    "run04_ecapa_concat_5to12": RunSpec(
        name="run04_ecapa_concat_5to12",
        embedding_model="speechbrain/spkrec-ecapa-voxceleb",
        enrollment_dim=192,
        min_enrollment_duration=5.0,
        max_enrollment_duration=12.0,
        enrollment_selection="longest_first",
    ),
    "run05_wespeaker_topk_mean_12s": RunSpec(
        name="run05_wespeaker_topk_mean_12s",
        embedding_model="pyannote/wespeaker-voxceleb-resnet34-LM",
        enrollment_dim=256,
        min_enrollment_duration=4.5,
        max_enrollment_duration=12.0,
        embedding_aggregation="mean",
        enrollment_selection="topk_longest",
        enrollment_segment_min_duration=1.5,
        enrollment_max_segments=3,
        l2_normalize_embedding=True,
    ),
    "run06_redimnet2b6_concat_5to12": RunSpec(
        name="run06_redimnet2b6_concat_5to12",
        embedding_model="palabraai/redimnet2-b6-lm",
        enrollment_dim=192,
        min_enrollment_duration=5.0,
        max_enrollment_duration=12.0,
        wavlm_src="wavlm_large",
        wavlm_layer_num=25,
        wavlm_feat_dim=1024,
        enrollment_selection="longest_first",
    ),
}
