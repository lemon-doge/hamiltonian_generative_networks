# Hamiltonian Generative Networks from mass–spring videos

Can two models reconstruct a short clip equally well, yet differ in how long they keep the oscillator on track? This project compares leapfrog and explicit Euler during training, then swaps integrators on each frozen checkpoint.

## Ubuntu 20.04 server

Use Python 3.10 or 3.11 with venv support, an NVIDIA driver supporting CUDA 12.8, and four visible GPUs. From this directory:

```bash
nvidia-smi
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
bash run.sh smoke
bash run.sh full
```

The optional `bash run.sh pilot` runs one seed of each model/solver training condition for 3,000 updates. Smoke uses two updates. Full uses 15,000 updates, batch size 16, Adam at 0.00015 and 50,000 training / 10,000 test trajectories. It runs Euler and leapfrog with seeds 0, 1 and 2, plus one CampusAI leapfrog baseline with seed 0. The launcher assigns one process per GPU in two waves. Each process evaluates its checkpoint with both solvers. Model training uses float32. Repeating the command resumes each training job at its last saved checkpoint (every 1,000 updates and at completion), then regenerates its evaluations. Run only one launcher per output directory. Set HGN_OUTPUT to a different absolute directory for a fresh experiment.

## Files

| File | Purpose |
|---|---|
| requirements.txt | Pins the Linux CUDA 12.8 PyTorch wheel, NumPy and Matplotlib. |
| spring.py | Generates deterministic, disjoint trajectories using the analytic oscillator solution, saves clean and noisy positions, and renders 32×32 RGB frames on demand. |
| models.py | Implements the independent variational encoder, latent position/momentum, learned separable energy, differentiable solvers, decoder and rollout. Also adapts the upstream model modules. |
| reference/ | Contains the four unchanged CampusAI network files, its unchanged integrator and upstream MIT license. |
| experiment.py | Trains one model, checkpoints optimizer and RNG state, records split hashes, evaluates both solvers and saves per-trajectory metrics. |
| report.py | Aggregates runs, plots mean curves with one standard deviation across seeds when available, and makes simulator/prediction filmstrips. |
| run.sh | Generates the split once, dispatches smoke, pilot or full jobs, and runs the report after all jobs succeed. |

## Protocol and interpretation

The simulator uses mass 0.5, spring constant 2 and initial radius sampled uniformly on [0.1, 1]. Both the simulation and model use a time step of 0.125. Only position affects rendering. Gaussian observation noise has standard deviation 0.1. Training reconstructs the same 30 frames the encoder sees. At evaluation the posterior mean initializes each paired rollout. Frames 30–119 are genuine extrapolation. Identically seeded models receive the same minibatch indices.

The independent model uses a compact vector latent and a fixed KL weight of 0.001 (mean over latent coordinates), choices that differ from the original spatial latent and GECO objective. Both implementations use the common trainer, renderer, loss and evaluator. CampusAI uses a 30-frame context here in place of its default five. Its published leapfrog advances position using the half-step momentum directly. Our leapfrog differentiates the learned kinetic energy. The comparison therefore includes differences in both architecture and integration. The within-checkpoint solver swaps isolate the numerical effect within each implementation.

## Outputs

Open `artifacts/full/runs/comparison.csv` for one row per model, seed, training solver and evaluation solver (14 rows). The matched implementation comparison uses seed 0, leapfrog training and leapfrog evaluation. For solver effects compare evaluations within one checkpoint. For training effects compare the three paired independent seeds. `comparison.png` plots native-solver curves. Each run folder has two filmstrips, a checkpoint, protocol metadata, test split fingerprints and two NPZ files. NPZ arrays contain a row per test trajectory in saved split order and curves of pixel MSE, position MAE in pixels, and absolute learned-energy drift by frame. Position uses a background-subtracted centroid of the decoded red channel, compared to the clean simulator position. A flat prediction falls back to image center.

For comparison with the original Tables 1 and 2, multiply recon_mse and energy_var_30 by 10,000. The original Table 2 uses one example rollout. Our CSV averages per-trajectory time variances across the test split. Learned energy units vary between models, so interpret energy together with position error. The paper's mass–spring test pixel MSE ×10,000 was 6.23 for leapfrog and 6.20 for Euler.

Sources: [Toth et al.](https://arxiv.org/abs/1909.13789v2), [CampusAI source at the included revision](https://github.com/CampusAI/Hamiltonian-Generative-Networks/tree/702d3ff3aec40eba20e17c5a1612b5b0b1e2f831), [PyTorch CUDA wheel installation](https://pytorch.org/get-started/previous-versions/).
