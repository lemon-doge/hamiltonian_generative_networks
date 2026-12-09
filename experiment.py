"""Train one HGN and score the same checkpoint using both solvers."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from models import CampusHGN, IndependentHGN, CONTEXT, rollout
from spring import HORIZON, render


def train(args, model, coords, path, protocol):
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-4)
    sampler = torch.Generator().manual_seed(args.seed + 1000)
    start = 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["protocol"] != protocol or state["step"] > args.steps:
            raise ValueError(f"Incompatible checkpoint {path}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        sampler.set_state(state["sampler"])
        torch.set_rng_state(state["cpu_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["gpu_rng"])
        start = state["step"]
    model.train()
    for step in range(start + 1, args.steps + 1):
        ids = torch.randint(len(coords), (args.batch,), generator=sampler)
        clip = render(coords[ids].to(args.device))
        optimizer.zero_grad(set_to_none=True)
        pred, _, mu, logvar = rollout(model, clip, CONTEXT, args.solver)
        mse = (pred-clip).square().mean()
        kl = .5 * (mu.square() + logvar.exp() - 1 - logvar).mean()
        loss = mse + args.beta*kl
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite objective at step {step}")
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == args.steps:
            print(f"step={step} mse={mse.item():.7f} kl={kl.item():.6f}", flush=True)
        if step % 1000 == 0 or step == args.steps:
            tmp = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            protocol=protocol, step=step, sampler=sampler.get_state(),
                            cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()
                            if args.device == "cuda" else None), tmp)
            tmp.replace(path)


def evaluate(args, model, coords, folder, solver):
    model.eval()
    totals = np.zeros((HORIZON, 3))
    records = []
    for start in range(0, len(coords), args.eval_batch):
        batch = coords[start:start+args.eval_batch].to(args.device)
        truth = render(batch)
        pred, energy, _, _ = rollout(model, truth[:, :CONTEXT], HORIZON, solver)
        if not torch.isfinite(pred).all() or not torch.isfinite(energy).all():
            raise FloatingPointError(f"Nonfinite {solver} rollout")
        pixel = (pred-truth).square().mean((2,3,4))
        red = pred[:,:,0]
        background = red.flatten(2).median(2).values
        rows = (red-background[...,None,None]).clamp_min(0).sum(-1)
        mass = rows.sum(-1)
        y = (rows * torch.arange(32, device=args.device)).sum(-1)/mass.clamp_min(1e-8)
        y = torch.where(mass > 1e-8, y, 15.5)
        error = (y - (15.5 + 10*batch[...,0])).abs()
        drift = (energy-energy[:,:1]).abs()
        totals += torch.stack((pixel,error,drift), -1).sum(0).cpu().numpy()
        records.append(torch.stack((pixel[:,:CONTEXT].mean(1), pixel[:,CONTEXT:].mean(1),
                                    error[:,CONTEXT:].mean(1), energy[:,:CONTEXT].var(1, unbiased=False),
                                    drift.max(1).values), 1).cpu().numpy())
        if start == 0:
            indices = [0,10,29,30,59,89,119]
            np.save(folder/f"{solver}-frames.npy",
                    torch.stack((truth[0,indices],pred[0,indices])).cpu().numpy())
    values = np.concatenate(records)
    names = ["recon_mse","forecast_mse","forecast_position_mae_px","energy_var_30","max_energy_drift_120"]
    np.savez_compressed(folder/f"{solver}.npz", per_trajectory=values, columns=names,
                        curves=totals/len(coords))
    return dict(zip(names, values.mean(0,dtype=np.float64).tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=["own","campus"], required=True)
    parser.add_argument("--solver", choices=["euler","leapfrog"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--beta", type=float, default=.001)
    parser.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    args = parser.parse_args()
    if min(args.steps,args.batch,args.eval_batch) < 1:
        parser.error("step and batch counts must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    folder = args.out/f"{args.model}-{args.solver}-s{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    protocol = dict(model=args.model,solver=args.solver,seed=args.seed,beta=args.beta,
                    batch=args.batch,device=args.device)
    splits = {}
    for name in ("train","test"):
        path = args.data/f"{name}.npy"
        protocol[name+"_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        splits[name] = torch.from_numpy(np.load(path))
    model = (CampusHGN() if args.model == "campus" else IndependentHGN()).to(args.device)
    train(args, model, splits["train"], folder/"training.pt", protocol)
    result = {solver:evaluate(args,model,splits["test"],folder,solver) for solver in ("leapfrog","euler")}
    tmp = folder/"results.tmp"
    tmp.write_text(json.dumps(dict(protocol=protocol, steps=args.steps, metrics=result), indent=2))
    tmp.replace(folder/"results.json")
