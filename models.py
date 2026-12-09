"""Variational Hamiltonian models, with a shared rollout interface."""
import torch
from torch import nn

DT = 0.125
CONTEXT = 30


class IndependentHGN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3 * CONTEXT, 32, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(1024, 64))
        self.transform = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 32))
        self.kinetic = self.energy_net()
        self.potential = self.energy_net()
        self.decoder = nn.Sequential(
            nn.Linear(16, 1024), nn.Unflatten(1, (64, 4, 4)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Sigmoid())

    @staticmethod
    def energy_net():
        return nn.Sequential(nn.Linear(16, 64), nn.Softplus(), nn.Linear(64, 64),
                             nn.Softplus(), nn.Linear(64, 1))

    def initial(self, clip):
        mu, logvar = self.encoder(clip.flatten(1, 2)).chunk(2, 1)
        logvar = logvar.clamp(-12, 8)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
        q, p = self.transform(z).chunk(2, 1)
        return q, p, mu, logvar

    def energy(self, q, p):
        return self.kinetic(p) + self.potential(q)

    def gradient(self, net, x):
        return torch.autograd.grad(net(x).sum(), x, create_graph=self.training)[0]

    def step(self, q, p, solver):
        force = -self.gradient(self.potential, q)
        if solver == "euler":
            return q + DT * self.gradient(self.kinetic, p), p + DT * force
        half = p + 0.5 * DT * force
        q = q + DT * self.gradient(self.kinetic, half)
        return q, half - 0.5 * DT * self.gradient(self.potential, q)


class CampusHGN(nn.Module):
    """Use CampusAI's published networks and integrators with their default widths."""
    def __init__(self):
        super().__init__()
        from reference.encoder_net import EncoderNet
        from reference.transformer_net import TransformerNet
        from reference.hamiltonian_net import HamiltonianNet
        from reference.decoder_net import DecoderNet
        from reference.integrator import Integrator
        self.encoder = EncoderNet(CONTEXT, 3, 48, 6, [32] + [64]*6, [3]*8, [1]*8)
        self.transform = TransformerNet(48, 16, 1, [64, 64], [3]*3, [2]*3)
        self.energy = HamiltonianNet([16, 4, 4], 3, [32, 64, 64, 64], [3, 2, 2, 2, 2],
                                    [1, 2, 1, 1, 1], [1, 0, [0,1,0,1], [0,1,0,1], 0])
        self.decoder = DecoderNet(16, 3, 3, [64]*3, [3]*4)
        self.solvers = {s.lower(): Integrator(DT, s) for s in ("Euler", "Leapfrog")}

    def initial(self, clip):
        z, mu, logvar = self.encoder(clip.flatten(1, 2), sample=self.training)
        q, p = self.transform(z)
        return q, p, mu, logvar

    def step(self, q, p, solver):
        return self.solvers[solver].step(q, p, self.energy)


def rollout(model, clip, frames, solver):
    q, p, mu, logvar = model.initial(clip)
    images, energies = [], []
    for t in range(frames):
        if model.training:
            images.append(model.decoder(q))
        else:
            # State gradients drive the solver, but evaluation can discard past graphs.
            q = q.detach().requires_grad_()
            p = p.detach().requires_grad_()
            with torch.no_grad():
                energies.append(model.energy(q, p).reshape(len(q)))
                images.append(model.decoder(q))
        if t + 1 < frames:
            q, p = model.step(q, p, solver)
    return torch.stack(images, 1), torch.stack(energies, 1) if energies else None, mu, logvar
