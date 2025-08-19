import logging
from pathlib import Path
import datetime as dt
from typing import Optional
from dataclasses import dataclass

from transformers import HfArgumentParser
from pi0.dataset import LeRobotDataset, MultiLeRobotDataset
from pi0.transforms import ImageTransforms, ImageTransformsConfig
from tqdm import tqdm

from transformers import AutoProcessor

"""configs"""
@dataclass
class TrainPipelineConfig:
    """ dataset parameters """    
    repo_id: Optional[list[str]|str] = "libero_spatial_no_noops_1.0.0_lerobot"
    root: Optional[str] = None
    revision: Optional[str] = None
    video_backend: Optional[str] = "torchcodec"
    use_imagenet_stats: Optional[bool] = False
    weights: Optional[dict] = None
    use_sampler: Optional[bool] = None
    video_keys: Optional[list[str]] = None
    drop_n_last_frames: Optional[int] = None

    """ model parameters """
    model_name_or_path: Optional[str] = "../pretrained/Qwen2.5-VL-3B-Instruct"
    chunk_size: Optional[int] = 10
    max_action_dim: Optional[int] = 32

    """save parameters"""
    run_name: Optional[str] = "fast"
    output_dir: Optional[str] = None

    def __post_init__(self):
        self.output_dir = f"outputs/fast-tokenizer/{dt.datetime.now():%Y-%m-%d/%H-%M-%S}_{self.run_name}"

"""Handles setting up delta timestamps and image transforms before creating dataset."""
def make_dataset(
    cfg: TrainPipelineConfig, **kwargs
) -> LeRobotDataset | MultiLeRobotDataset:
    logging.warning("Apply full image transforms .")
    image_transforms = ImageTransforms(ImageTransformsConfig())

    dataset_repo_ids = cfg.repo_id.split(" ")
    if len(dataset_repo_ids) == 1 and not dataset_repo_ids[0].endswith(".yaml"):
        delta_timestamps = {"action": list(range(cfg.chunk_size))}
        dataset = LeRobotDataset(
            cfg.repo_id,
            root=cfg.root,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
            revision=cfg.revision,
            video_backend=cfg.video_backend,
        )
    else:
        kwargs = {"use_sampler": cfg.use_sampler}
        from pprint import pformat

        delta_timestamps = {}
        if cfg.repo_id.endswith(".yaml"):
            import yaml
            datasets_config = yaml.safe_load(Path(cfg.repo_id).read_text())[
                "datasets"
            ]
            dataset_repo_ids = list(datasets_config.keys())
            kwargs["datasets_config"] = datasets_config

        for ds in dataset_repo_ids:
            delta_timestamps[ds] = {"action": list(range(cfg.chunk_size))}

        dataset = MultiLeRobotDataset(
            repo_ids=dataset_repo_ids,
            root=cfg.root,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
            video_backend=cfg.video_backend,
            **kwargs,
        )

        logging.info(
            "Multiple datasets were provided. Applied the following index mapping to the provided datasets: \n"
            f"{pformat(dataset.repo_id_to_index, indent=2)}"
        )
    return dataset


def main():
    parser = HfArgumentParser((TrainPipelineConfig))
    (training_args,) = parser.parse_args_into_dataclasses()
    
    fast_processor = AutoProcessor.from_pretrained(
        training_args.model_name_or_path,
        trust_remote_code=True, use_fast=True
    )
    
    dataset = make_dataset(training_args)
    actions_data = []
    for i, data in tqdm(enumerate(dataset)):
        actions_data.append(data["action"].numpy())

    """start fit bpe"""
    fast_processor.fit(
        actions_data, 
        scale=10.0,
        vocab_size=2048,
        time_horizon=training_args.chunk_size,
        action_dim=training_args.max_action_dim,
    )

    fast_processor.save_pretrained(training_args.output_dir)
    print(f"DONE! BPE saved to {training_args.output_dir}")

if __name__ == "__main__":
    main()