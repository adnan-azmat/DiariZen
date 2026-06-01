# Streaming Target-Conditioned STNO

This repository adds a target-conditioned STNO diarization model for streaming-style inference. The model receives mixed audio plus an enrollment embedding for one target speaker and predicts frame-level activity for:

- `target_active`: whether the enrolled target speaker is active
- `other_active`: whether any non-target speaker is active

The four STNO states are derived from those two binary heads:

```text
target=0 other=0 -> S  silence
target=1 other=0 -> T  target only
target=0 other=1 -> N  non-target only
target=1 other=1 -> O  overlap
```

## Architecture

The model is implemented in `diarizen/models/eend/model_wavlm_conformer_target.py`.

Compared with the original DiariZen WavLM-Conformer diarization model, this version removes anonymous speaker-slot prediction and powerset classification. Instead:

1. WavLM encodes the audio chunk.
2. WavLM layers are combined with a learned weighted sum.
3. Features are projected and normalized.
4. A target enrollment embedding is projected by a small MLP.
5. Acoustic frame features are conditioned on the enrollment embedding with FiLM, additive, or concat conditioning.
6. A Conformer encoder produces contextual frame features.
7. A 2-head classifier outputs logits for target activity and other-speaker activity.

The default configs use FiLM conditioning and `pyannote/wespeaker-voxceleb-resnet34-LM` enrollment embeddings.

## Training Data

The included configs train on the local diarization manifests under:

```text
/home3/adnan/data/diarization_datasets/AllDiairizationDataset/all_data/train/
/home3/adnan/data/diarization_datasets/AllDiairizationDataset/all_data/dev/
```

Each split provides:

- `wav.scp`: session id to audio path
- `rttm`: speaker activity annotations
- `all.uem`: scoring/training regions

For each chunk, the dataset selects an active speaker as the target, builds enrollment audio from target-only regions, and creates two frame labels: target active and any other speaker active. STNO labels are derived from these two labels for debugging and metrics.

## Training

Main files:

- `recipes/target_stno/dataset.py`
- `recipes/target_stno/trainer_dual_opt.py`
- `recipes/target_stno/run_dual_opt.py`
- `recipes/target_stno/conf/wavlm_target_stno.toml`
- `recipes/target_stno/conf/wavlm_target_stno_full.toml`

Basic training:

```bash
cd /home3/adnan/repos/DiariZen/recipes/target_stno
accelerate launch run_dual_opt.py -C conf/wavlm_target_stno.toml -M train
```

Full-data helper flow:

```bash
cd /home3/adnan/repos/DiariZen/recipes/target_stno
python full_run.py list-runs
python full_run.py prepare --run run04_ecapa_concat_5to12
sbatch --export=RUN_NAME=run04_ecapa_concat_5to12,STNO_GPU_IDS=0,1,2 slurm_train_full_4gpu.sbatch
```

The full-data SLURM flow can precompute enrollment embeddings, verify the cache, and launch training.

## Inference

The inference wrapper is `diarizen/pipelines/target_conditioned.py`.

Load from an experiment checkpoint:

```python
from diarizen.pipelines.target_conditioned import TargetConditionedSTNOPipeline

pipeline = TargetConditionedSTNOPipeline.from_experiment(
    config_path="recipes/target_stno/exp/wavlm_target_stno/config.toml",
    checkpoint_path="recipes/target_stno/exp/wavlm_target_stno/checkpoints/epoch_0016/pytorch_model.bin",
)
```

Offline inference over a full recording:

```python
result = pipeline.infer_offline(
    mixed_audio="mixed.wav",
    reference_audio="target_enrollment.wav",
)
```

Streaming-style inference with a rolling lookback window:

```python
result = pipeline.infer_streaming(
    mixed_audio="mixed.wav",
    reference_audio="target_enrollment.wav",
    chunk_s=5.0,
    lookback_s=20.0,
)
```

The result dictionary contains:

- `logits`: raw `[frames, 2]` target/other logits
- `probs`: sigmoid probabilities for the two heads
- `binary`: thresholded target/other activity
- `stno`: derived `[4, frames]` STNO one-hot timeline

The model itself does not decide where enrollment comes from. That is an inference setup choice made by the caller. The generic pipeline only consumes mixed audio plus either reference audio or a precomputed target embedding.
