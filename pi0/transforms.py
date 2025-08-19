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
from typing import Any
from dataclasses import dataclass, field
from torchvision.transforms import v2
from torchvision.transforms.v2 import Transform
from lerobot.common.datasets.transforms import RandomSubsetApply, SharpnessJitter, ImageTransformConfig
from lerobot.configs.types import FeatureType, PolicyFeature

"""Image and Wrist transforms for the LeRobot dataset."""
@dataclass
class ImageTransformsConfig:
    enable: bool = True
    max_num_transforms: int = 3
    random_order: bool = True
    tfs: dict[str, ImageTransformConfig] = field(
        default_factory=lambda: {
            "brightness": ImageTransformConfig(
                type="ColorJitter", kwargs={"brightness": (0.8, 1.2)},
            ),
            "contrast": ImageTransformConfig(
                type="ColorJitter", kwargs={"contrast": (0.8, 1.2)},
            ),
            "saturation": ImageTransformConfig(
                type="ColorJitter", kwargs={"saturation": (0.5, 1.5)},
            ),
            "hue": ImageTransformConfig(
                type="ColorJitter", kwargs={"hue": (-0.05, 0.05)},
            ),
            "sharpness": ImageTransformConfig(
                type="SharpnessJitter", kwargs={"sharpness": (0.5, 1.5)},
            ),
            # "crop_resize": ImageTransformConfig(
            #     type="RandomCrop", kwargs={"size": (224, 224), "scale": (0.95, 0.95), "ratio": (1.0, 1.0)},
            # ),
            "rotate": ImageTransformConfig(
                type="RadomRotate", kwargs={"degrees": (-3, 3)},
            ),
        }
    )

class ImageTransforms(Transform):
    """A class to compose image transforms based on configuration."""
    def __init__(self, cfg: ImageTransformsConfig) -> None:
        super().__init__()
        self._cfg = cfg
        self.weights = []
        self.transforms = {}
        self.post_transform = v2.RandomResizedCrop(size=(224, 224), scale=(0.95, 0.95), ratio=(1.0, 1.0))

        for tf_name, tf_cfg in cfg.tfs.items():
            if tf_cfg.weight <= 0.0:
                continue
            match tf_cfg.type:
                case "Identity":
                    self.transforms[tf_name] = v2.Identity(**tf_cfg.kwargs)
                case "ColorJitter":
                    self.transforms[tf_name] = v2.ColorJitter(**tf_cfg.kwargs)
                case "SharpnessJitter":
                    self.transforms[tf_name] = SharpnessJitter(**tf_cfg.kwargs)
                case "RadomRotate":
                    self.transforms[tf_name] = v2.RandomRotation(**tf_cfg.kwargs)
                case "RandomCrop":
                    self.transforms[tf_name] = v2.RandomResizedCrop(**tf_cfg.kwargs)
                case _:
                    self.transforms[tf_name] = v2.Identity(**tf_cfg.kwargs)
            self.weights.append(tf_cfg.weight)

        n_subset = min(len(self.transforms), cfg.max_num_transforms)
        if n_subset == 0 or not cfg.enable:
            self.tf = v2.Identity()
        else:
            self.tf = RandomSubsetApply(
                transforms=list(self.transforms.values()),
                p=self.weights,
                n_subset=n_subset,
                random_order=cfg.random_order,
            )

    def forward(self, *inputs: Any) -> Any:
        outputs = self.tf(*inputs)
        return self.post_transform(outputs)
    
def dataset_to_policy_features(features: dict[str, dict]) -> dict[str, PolicyFeature]:
    policy_features = {}
    for key, ft in features.items():
        shape = ft["shape"]
        if ft["dtype"] in ["image", "video"]:
            type = FeatureType.VISUAL
            if len(shape) != 3: raise ValueError(f"Number of dimensions of {key} != 3 (shape={shape})")
            names = ft["names"]
            # Backward compatibility for "channel" which is an error introduced in LeRobotDataset v2.0 for ported datasets.
            if names[2] in ["channel", "channels"]:  # (h, w, c) -> (c, h, w)
                shape = (shape[2], shape[0], shape[1])
        elif key == "observation.environment_state":
            type = FeatureType.ENV
        elif key.startswith("observation"):
            type = FeatureType.STATE
        elif key.startswith("action"):
            type = FeatureType.ACTION
        else:
            continue
        policy_features[key] = PolicyFeature(
            type=type,
            shape=shape,
        )
    return policy_features