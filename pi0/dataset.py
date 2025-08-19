#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
from pathlib import Path
from typing import Any, Callable

import torch
import torch.utils
from torch.utils.data import ConcatDataset
import bisect
import datasets
from datasets import load_dataset

from lerobot.common.constants import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import (
    LeRobotDataset as BaseLeRobotDataset, 
    MultiLeRobotDataset as BaseMultiLeRobotDataset
)
from lerobot.common.datasets.utils import hf_transform_to_torch
from pi0.transforms import dataset_to_policy_features
from lerobot.configs.types import NormalizationMode
from lerobot.common.constants import ACTION, OBS_ROBOT
from lerobot.common.policies.normalize import Normalize

UNI_VIDEO_KEY_PREFIX = "observation.images.image"

"""Lerobot Dataset class with wirst transforms and fast data query."""
class LeRobotDataset(BaseLeRobotDataset):
    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        episodes: list[int] | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[list[float]] | None = None,
        tolerance_s: float = 1e-4,
        revision: str | None = None,
        force_cache_sync: bool = False,
        download_videos: bool = True,
        video_backend: str | None = None,
        select_video_keys: list[str] | None = None,
    ):
        super().__init__(
            repo_id=repo_id,
            root=root,
            episodes=episodes,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
            tolerance_s=tolerance_s,
            revision=revision,
            force_cache_sync=force_cache_sync,
            download_videos=download_videos,
            video_backend=video_backend,
        )
        self.select_video_keys = select_video_keys
        if select_video_keys: # remove unused video features for efficiency
            keys = list(filter(lambda x: x not in select_video_keys, self.meta.video_keys))
            if keys: logging.warning(f"remove unused video features {keys} of {self.repo_id}")
            for k in keys: self.features.pop(k)

        """distributed dataset dispatch
        if torch.distributed.is_initialized():
            self.total_ranks = torch.distributed.get_world_size()
            self.cur_rank_id = torch.distributed.get_rank()
        else:
            self.total_ranks = 1
            self.cur_rank_id = 0
        self.frame_per_rank = len(self.hf_dataset) // self.total_ranks
        self.frame_start = self.frame_per_rank * self.cur_rank_id
        item = self.hf_dataset[self.frame_per_rank * (self.cur_rank_id + 1) -1]
        ep_idx = item["episode_index"].item()
        ep_end = self.episode_data_index["to"][ep_idx]
        self.frame_end = min(ep_end, self.frame_per_rank * (self.cur_rank_id + 1) + len(self.delta_timestamps["action"]))
        self.hf_dataset = datasets.Dataset.from_dict(self.hf_dataset[self.frame_start:self.frame_end])
        TODO: @num_frames, @_get_query_indices
        """

    def load_hf_dataset(self) -> datasets.Dataset:
        """hf_dataset contains all the observations, states, actions, rewards, etc."""
        if self.episodes is None:
            path = str(self.root / "data")
            hf_dataset = load_dataset("parquet", data_dir=path, split="train", keep_in_memory=True)
        else:
            files = [str(self.root / self.meta.get_data_file_path(ep_idx)) for ep_idx in self.episodes]
            hf_dataset = load_dataset("parquet", data_files=files, split="train", keep_in_memory=True)
        hf_dataset.set_transform(hf_transform_to_torch)

        return hf_dataset

    def _get_query_timestamps(
        self,
        current_ts: float,
        query_indices: dict[str, list[int]] | None = None,
    ) -> dict[str, list[float]]:
        query_timestamps = {}
        for key in self.meta.video_keys:
            if query_indices is not None and key in query_indices:
                timestamps = self.hf_dataset[query_indices[key]]["timestamp"]
                query_timestamps[key] = torch.stack(timestamps).tolist()
            else:
                query_timestamps[key] = [current_ts]

        return query_timestamps

    def _query_hf_dataset(self, query_indices: dict[str, list[int]]) -> dict:
        return {
            key: torch.stack(self.hf_dataset[q_idx][key])
            for key, q_idx in query_indices.items()
            if key not in self.meta.video_keys
        }

    def __len__(self):
        return self.num_frames

    def __getitem__(self, idx) -> dict:
        item = self.hf_dataset[idx]
        ep_idx = item["episode_index"].item()

        query_indices = None
        if self.delta_indices is not None:
            query_indices, padding = self._get_query_indices(idx, ep_idx)
            query_result = self._query_hf_dataset(query_indices)
            item = {**item, **padding}
            for key, val in query_result.items():
                item[key] = val

        if len(self.meta.video_keys) > 0:
            current_ts = item["timestamp"].item()
            query_timestamps = self._get_query_timestamps(current_ts, query_indices)
            video_frames = self._query_videos(query_timestamps, ep_idx)
            item = {**video_frames, **item}

        if self.image_transforms is not None:
            for cam in self.meta.camera_keys: 
                item[cam] = self.image_transforms(item[cam])
        task_idx = item["task_index"].item()
        item["task"] = self.meta.tasks[task_idx]
        return self.post_process(item)
    
    @property
    def stats(self) -> datasets.Features:
        return self.meta.stats

    def post_process(self, item: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """ unify video keys across datasets """
        for k in ["timestamp", "frame_index", "episode_index", "task_index", "index"]: item.pop(k)
        return item

class MultiLeRobotDataset(BaseMultiLeRobotDataset):
    """A dataset consisting of multiple underlying `LeRobotDataset`s.

    The underlying `LeRobotDataset`s are effectively concatenated, and this class adopts much of the API
    structure of `LeRobotDataset`.
    """
    def __init__(
        self,
        repo_ids: list[str],
        root: str | Path | None = None,
        episodes: dict | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[list[float]] | None = None,
        tolerances_s: dict | None = None,
        download_videos: bool = True,
        video_backend: str | None = None,
        weights: list[float] | None = None,
        **kwargs: Any,
    ):
        self.repo_ids = repo_ids
        self.root = Path(root) if root else HF_LEROBOT_HOME
        self.tolerances_s = tolerances_s or {repo_id: 1e-4 for repo_id in repo_ids}
        self.use_sampler = kwargs.get("use_sampler", False)
        self.datasets_config = kwargs.get("datasets_config", None)

        self._datasets = [
            LeRobotDataset(
                repo_id,
                root=self.root / repo_id,
                episodes=episodes[repo_id] if episodes else None,
                image_transforms=image_transforms,
                delta_timestamps=delta_timestamps[repo_id],
                tolerance_s=self.tolerances_s[repo_id],
                download_videos=download_videos,
                video_backend=video_backend,
                select_video_keys=self.datasets_config[repo_id]["select_video_keys"] if self.datasets_config else None
            )
            for repo_id in repo_ids
        ]

        self.cumulative_sizes = ConcatDataset.cumsum(self._datasets)
        self.weights = torch.DoubleTensor(weights or [len(ds) / self.cumulative_sizes[-1] for ds in self._datasets])
        self.sampler = torch.multinomial(
            self.weights, 
            num_samples=self.cumulative_sizes[-1],
            replacement=True,
            )
        
        self.image_transforms = image_transforms
        self.delta_timestamps = delta_timestamps

        """set nomalizer for mutiple datasets."""
        features = dataset_to_policy_features(self.features)
        normalization_mapping = kwargs.get("normalization_mapping", {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD
        })
        self.normalize_fea = Normalize(features, normalization_mapping, self.stats)

    def __len__(self):
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # https://github.com/pytorch/pytorch/blob/b6929aef08eff63e67094ccec2233b6bfdec931d/torch/utils/data/dataset.py#L300
        if idx >= len(self): 
            raise IndexError(f"Index {idx} out of bounds.")
        
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        item = self._datasets[dataset_idx][sample_idx]
        item["dataset_index"] = torch.tensor(dataset_idx)
        return self.post_process(item)
    
    def __sample__(self, idx: int) -> dict[str, torch.Tensor]:
        """Sample a batch of items from the dataset."""
        ds_idx = self.sampler[idx]
        sample_idx = torch.randint(0, len(self._datasets[ds_idx]), (1,))
        item = self._datasets[ds_idx][sample_idx]
        item["dataset_index"] = torch.tensor(ds_idx)
        return self.post_process(item)
    
    def post_process(self, item: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """ unify video keys across datasets """
        dataset_index = item.pop("dataset_index")
        repo_id = self.repo_ids[dataset_index.item()]
        
        # unify video keys
        select_video_keys = self.datasets_config[repo_id]["select_video_keys"] if self.datasets_config else None
        for i, k in enumerate(select_video_keys or self._datasets[dataset_index].meta.video_keys):
            item[f"{UNI_VIDEO_KEY_PREFIX}{i}"] = item.pop(k, torch.zeros(3, 224, 224))
        
        # nomalize input and output features
        for k in [ACTION, OBS_ROBOT]:
            fea = f"{k}.{repo_id}" # NOTE: only buffer will be replaced with `_`
            item[k] = self.normalize_fea({fea: item[k]})[fea]
        return item

    @property
    def features(self) -> datasets.Features:
        features = {}
        for dataset in self._datasets:
            meta_features, video_key = dataset.meta.features, dataset.meta.video_keys
            features.update({f"{k}.{dataset.repo_id}": v for k, v in meta_features.items() if k not in video_key})
            features.update({f"{UNI_VIDEO_KEY_PREFIX}{i}": meta_features[k] for i, k in enumerate(video_key)})
        return features

    @property
    def stats(self) -> datasets.Features:
        stats = {}
        for dataset in self._datasets:
            meta_stats, video_key = dataset.meta.stats, dataset.meta.video_keys
            stats.update({f"{k}.{dataset.repo_id}": v for k, v in meta_stats.items() if k not in video_key})
            # we drop the video key from stats
            # stats.update({f"{UNI_VIDEO_KEY_PREFIX}{i}.{dataset.repo_id}": meta_stats[k] for i, k in enumerate(video_key)})
        return stats

    def __iter__(self):
        for i in range(len(self)): 
            if not self.use_sampler:
                data = self.__getitem__(i)
            else:
                data = self.__sample__(i)
            yield data

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  Repository IDs: '{self.repo_ids}',\n"
            f"  Number of Samples: {self.num_frames},\n"
            f"  Number of Episodes: {self.num_episodes},\n"
            f"  Type: {'video (.mp4)' if self.video else 'image (.png)'},\n"
            f"  Recorded Frames per Second: {self.fps},\n"
            f"  Camera Keys: {self.camera_keys},\n"
            f"  Video Frame Keys: {self.video_frame_keys if self.video else 'N/A'},\n"
            f"  Transformations: {self.image_transforms},\n"
            f"  Dataset weights: {self.weights}, \n"
            f")"
        )