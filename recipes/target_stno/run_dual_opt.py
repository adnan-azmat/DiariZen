import argparse
from functools import partial
from pathlib import Path

import toml
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from torch.utils.data import DataLoader

from diarizen.ckpt_utils import average_ckpt
from diarizen.logger import init_logging_logger
from diarizen.utils import instantiate

from dataset import TargetConditionedSTNODataset, _collate_fn


def run(config, resume, args):
    init_logging_logger(config)

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=config["trainer"]["args"]["gradient_accumulation_steps"],
        kwargs_handlers=[ddp_kwargs],
    )

    set_seed(config["meta"]["seed"], device_specific=True)

    model = instantiate(config["model"]["path"], args=config["model"]["args"])
    model_num_frames, model_rf_duration, model_rf_step = model.get_rf_info

    if config["finetune"]["finetune"]:
        accelerator.print("fine-tuning...")
        model = average_ckpt(config["finetune"]["ckpt_dir"], model)

    optimizer_small = instantiate(
        config["optimizer_small"]["path"],
        args={"params": model.wavlm_model.parameters()} | config["optimizer_small"]["args"],
    )
    optimizer_big = instantiate(
        config["optimizer_big"]["path"],
        args={"params": model.non_wavlm_parameters()} | config["optimizer_big"]["args"],
    )

    model, optimizer_small, optimizer_big = accelerator.prepare(model, optimizer_small, optimizer_big)

    train_dataset_config = config["train_dataset"]["args"]
    validate_dataset_config = config["validate_dataset"]["args"]
    for dataset_config in (train_dataset_config, validate_dataset_config):
        dataset_config["model_num_frames"] = model_num_frames
        dataset_config["model_rf_duration"] = model_rf_duration
        dataset_config["model_rf_step"] = model_rf_step

    if "train" in args.mode:
        train_dataset = instantiate(config["train_dataset"]["path"], args=train_dataset_config)
        if config["trainer"]["args"].get("auto_estimate_pos_weight", False):
            pos_weights = train_dataset.estimate_pos_weights()
            config["trainer"]["args"]["target_pos_weight"] = pos_weights["target"]
            config["trainer"]["args"]["other_pos_weight"] = pos_weights["other"]
        train_dataloader = DataLoader(
            dataset=train_dataset,
            collate_fn=_collate_fn,
            shuffle=True,
            **config["train_dataset"]["dataloader"],
        )
        train_dataloader = accelerator.prepare(train_dataloader)
    else:
        train_dataloader = None

    if "train" in args.mode or "validate" in args.mode:
        validate_dataset = instantiate(config["validate_dataset"]["path"], args=validate_dataset_config)
        validate_dataloader = DataLoader(
            dataset=validate_dataset,
            collate_fn=_collate_fn,
            shuffle=False,
            **config["validate_dataset"]["dataloader"],
        )
        validate_dataloader = accelerator.prepare(validate_dataloader)
    else:
        validate_dataloader = None

    trainer = instantiate(config["trainer"]["path"], initialize=False)(
        accelerator=accelerator,
        config=config,
        resume=resume,
        model=model,
        optimizer_small=optimizer_small,
        optimizer_big=optimizer_big,
    )

    for flag in args.mode:
        if flag == "train":
            trainer.train(train_dataloader, validate_dataloader)
        elif flag == "validate":
            trainer.validate(validate_dataloader)
        else:
            raise ValueError(f"Unknown mode: {flag}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Target-conditioned STNO training")
    parser.add_argument("-C", "--configuration", required=True, type=str, help="Configuration (*.toml).")
    parser.add_argument(
        "-M",
        "--mode",
        nargs="+",
        type=str,
        default=["train"],
        choices=["train", "validate"],
        help="Mode of the experiment.",
    )
    parser.add_argument("-R", "--resume", action="store_true", help="Resume from latest checkpoint.")
    args = parser.parse_args()

    config_path = Path(args.configuration).expanduser().absolute()
    config = toml.load(config_path.as_posix())
    config["meta"]["exp_id"] = config_path.stem
    config["meta"]["config_path"] = config_path.as_posix()
    run(config, args.resume, args)
