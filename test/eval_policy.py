import numpy as np
import torch
from PIL import Image
import argparse

argparser = argparse.ArgumentParser()
argparser.add_argument(
    "--pretrained_path",
    type=str,
    default=None,
    help="Path to the pretrained model",
)
argparser.add_argument(
    "--cls_name",
    type=str,
    default="pi0",
    help="Class name of the model",
)
argparser.add_argument(
    "--repo_id",
    type=str,
    default="libero_spatial_no_noops_1.0.0_lerobot",
    help="Class name of the model",
)
args = argparser.parse_args()

def auto_model_from_pretrained(path, **kwargs):
    import sys; sys.path.append(path)  # noqa
    cls_name = kwargs.pop("cls_name", "pi0")
    map_location = kwargs.pop("map_location", "cpu")
    
    if cls_name == "pi0":
        from modeling_pi0 import PI0Policy
        model = PI0Policy.from_pretrained(path, **kwargs)
    elif cls_name == "pi0fast":
        from modeling_pi0fast import PI0FASTPolicy
        model = PI0FASTPolicy.from_pretrained(path, **kwargs)
    else:
        raise ValueError(f"Unknown class name: {cls_name}")
    
    return model.to(map_location)

def eval_policy(policy):
    # set the observation (image, state, etc.)
    print(f"{policy.config.input_features} - {policy.config.output_features} 🤗")
    state = torch.rand(8)
    image = np.array(Image.open("test/example.png"))
    image = torch.from_numpy(image / 255).permute(2, 0, 1)
    
    observation = {
        "observation.state": state.unsqueeze(0).to("cuda"),
        "observation.images.image": image.unsqueeze(0).to("cuda"),
        "observation.images.wrist_image": image.unsqueeze(0).to("cuda"),
        "task": ["put the object in the box"],
        "repo_id": args.repo_id
    }

    # test inference time for the policy
    loops = 100
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(loops): 
        policy.select_action(observation)
    end.record()
    torch.cuda.synchronize()
    time = start.elapsed_time(end) / loops
    print(f"Time per inference: {time:.2f} ms, frequency: {1000 / time:.2f} Hz")

if __name__ == "__main__":
    policy = auto_model_from_pretrained(args.pretrained_path, cls_name=args.cls_name, map_location="cuda")
    policy.reset()
    eval_policy(policy)
