"""Generate compact coordinate splits and render identical RGB clips on demand."""
import argparse
from pathlib import Path
import numpy as np
import torch
from models import DT, CONTEXT

HORIZON = CONTEXT + 90


def generate(count, frames, seed):
    rng = np.random.default_rng(seed)
    radius = rng.uniform(.1, 1, (count, 1))
    angle = rng.uniform(0, 2*np.pi, (count, 1))
    # k=2, m=0.5, omega=2 and m*omega=1.
    clean = radius * np.cos(angle - 2*DT*np.arange(frames))
    visible = clean + rng.normal(0, .1, clean.shape)
    return np.stack((clean, visible), -1).astype("float32")


def render(coords):
    axis = torch.arange(32, device=coords.device)
    y = 15.5 + 10*coords[..., 1, None, None]
    distance2 = (axis[:, None]-y).square() + (axis-15.5).square()
    intensity = torch.sigmoid((6.25-distance2)*1.25)
    color = coords.new_tensor([1, .8, .15]).view(1, 1, 3, 1, 1)
    return intensity.unsqueeze(2)*color


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--train", type=int, default=50000)
    parser.add_argument("--test", type=int, default=10000)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    for name,count,frames,seed in [("train",args.train,CONTEXT,123),("test",args.test,HORIZON,456)]:
        path = args.folder/(name+".npy")
        if path.exists():
            if np.load(path, mmap_mode="r").shape != (count,frames,2):
                raise ValueError(f"Different split size at {path}")
            continue
        temp = path.with_suffix(".tmp.npy")
        np.save(temp, generate(count, frames, seed))
        temp.replace(path)
