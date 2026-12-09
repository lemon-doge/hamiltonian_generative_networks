"""Collect paired solver comparisons and plot the test-set trajectories."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
rows, groups = [], {}
for path in sorted(root.glob("*/results.json")):
    run = json.loads(path.read_text())
    cfg = run["protocol"]
    for solver, metrics in run["metrics"].items():
        rows.append(dict(model=cfg["model"], train_solver=cfg["solver"], seed=cfg["seed"],
                         eval_solver=solver, steps=run["steps"], **metrics))
        if solver == cfg["solver"]:
            key = f'{cfg["model"]} / {solver}'
            groups.setdefault(key, []).append(np.load(path.parent/f"{solver}.npz")["curves"])
        images = np.load(path.parent/f"{solver}-frames.npy")
        fig, axes = plt.subplots(2,7,figsize=(11,3.2))
        for j,t in enumerate([0,10,29,30,59,89,119]):
            axes[0,j].set_title(f"t={t}")
            for i in range(2):
                axes[i,j].imshow(images[i,j].transpose(1,2,0).clip(0,1))
                axes[i,j].set(xticks=[],yticks=[])
        axes[0,0].set_ylabel("Simulator")
        axes[1,0].set_ylabel("Model")
        fig.tight_layout()
        fig.savefig(path.parent/f"{solver}-filmstrip.png")
        plt.close(fig)
if not rows:
    raise SystemExit("No completed runs found")
with (root/"comparison.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
fig, axes = plt.subplots(1,3,figsize=(14,4))
for key, curves in groups.items():
    stack = np.stack(curves)
    for i,ax in enumerate(axes):
        mean = stack[:,:,i].mean(0)
        ax.plot(mean,label=key)
        if len(stack)>1:
            sd = stack[:,:,i].std(0,ddof=1)
            ax.fill_between(np.arange(len(mean)),np.maximum(0,mean-sd),mean+sd,alpha=.15)
for ax,label in zip(axes,["Pixel MSE","Position MAE (pixels)","Absolute learned-energy drift"]):
    ax.axvline(29.5,color="gray",linestyle="--")
    ax.set(xlabel="Frame",ylabel=label)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(root/"comparison.png", dpi=160)
plt.close(fig)
