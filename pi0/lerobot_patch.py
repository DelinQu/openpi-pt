import logging
from pathlib import Path

import torch
from lerobot.common.datasets.factory import resolve_delta_timestamps
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.common.envs.configs import EnvConfig
from lerobot.common.envs.utils import env_to_policy_features

# from lerobot.common.policies.factory import get_policy_class
from lerobot.common.policies.pretrained import PreTrainedPolicy
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType
from termcolor import colored
from torch import nn

from pi0.dataset import LeRobotDataset, MultiLeRobotDataset
from pi0.transforms import (
    ImageTransforms,
    ImageTransformsConfig,
    dataset_to_policy_features,
)

IMAGENET_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],  # (c,1,1)
    "std": [[[0.229]], [[0.224]], [[0.225]]],  # (c,1,1)
}

def make_policy(
    cfg: PreTrainedConfig,
    features: dict | None = None,
    stats: dict | None = None,
    env_cfg: EnvConfig | None = None,
    **kwargs,
) -> PreTrainedPolicy:
    policy_cls = kwargs.pop("policy_cls")
    if features is not None and stats is not None:
        features = dataset_to_policy_features(features)
        kwargs["dataset_stats"] = stats
    else:
        if not cfg.pretrained_path:
            logging.warning(
                "You are instantiating a policy from scratch and its features are parsed from an environment "
                "rather than a dataset. Normalization modules inside the policy will have infinite values "
                "by default without stats from a dataset."
            )
        features = env_to_policy_features(env_cfg)

    cfg.output_features = {
        key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION
    }
    cfg.input_features = {
        key: ft for key, ft in features.items() if key not in cfg.output_features
    }
    print(
        colored(
            f"input_features: {cfg.input_features}, \noutput_features: {cfg.output_features} 🤗",
            "yellow",
            attrs=["bold"],
        )
    )
    kwargs["config"] = cfg
    if cfg.pretrained_path:
        kwargs["pretrained_name_or_path"] = cfg.pretrained_path
        policy = policy_cls.from_pretrained(**kwargs)
    else:
        policy = policy_cls(**kwargs)

    # policy.to(cfg.device)
    assert isinstance(policy, nn.Module)

    # policy = torch.compile(policy, mode="reduce-overhead")
    return policy


"""Handles setting up delta timestamps and image transforms before creating dataset."""
def make_dataset(
    cfg: TrainPipelineConfig, **kwargs
) -> LeRobotDataset | MultiLeRobotDataset:
    logging.warning("Apply full image transforms .")
    image_transforms = ImageTransforms(ImageTransformsConfig())

    dataset_repo_ids = cfg.dataset.repo_id.split(" ")
    if len(dataset_repo_ids) == 1 and not dataset_repo_ids[0].endswith(".yaml"):
        ds_meta = LeRobotDatasetMetadata(
            cfg.dataset.repo_id, root=cfg.dataset.root, revision=cfg.dataset.revision
        )
        delta_timestamps = resolve_delta_timestamps(cfg.policy, ds_meta)
        dataset = LeRobotDataset(
            cfg.dataset.repo_id,
            root=cfg.dataset.root,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
            revision=cfg.dataset.revision,
            video_backend=cfg.dataset.video_backend,
        )
    else:
        kwargs = {"use_sampler": cfg.dataset.use_sampler}
        from pprint import pformat

        delta_timestamps = {}
        if cfg.dataset.repo_id.endswith(".yaml"):
            import yaml

            datasets_config = yaml.safe_load(Path(cfg.dataset.repo_id).read_text())[
                "datasets"
            ]
            dataset_repo_ids = list(datasets_config.keys())
            kwargs["datasets_config"] = datasets_config

        for ds in dataset_repo_ids:
            ds_meta = LeRobotDatasetMetadata(
                ds, root=cfg.dataset.root, revision=cfg.dataset.revision
            )
            delta_timestamps[ds] = resolve_delta_timestamps(cfg.policy, ds_meta)
        
        kwargs["normalization_mapping"] = cfg.policy.normalization_mapping
        dataset = MultiLeRobotDataset(
            repo_ids=dataset_repo_ids,
            root=cfg.dataset.root,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
            video_backend=cfg.dataset.video_backend,
            **kwargs,
        )

        logging.info(
            "Multiple datasets were provided. Applied the following index mapping to the provided datasets: \n"
            f"{pformat(dataset.repo_id_to_index, indent=2)}"
        )

    if cfg.dataset.use_imagenet_stats:
        if isinstance(dataset, MultiLeRobotDataset):
            for ds in dataset._datasets:
                for key in ds.meta.camera_keys:
                    for stats_type, stats in IMAGENET_STATS.items():
                        ds.meta.stats[key][stats_type] = torch.tensor(
                            stats, dtype=torch.float32
                        )
        else:
            for key in dataset.meta.camera_keys:
                for stats_type, stats in IMAGENET_STATS.items():
                    dataset.meta.stats[key][stats_type] = torch.tensor(
                        stats, dtype=torch.float32
                    )
    return dataset
