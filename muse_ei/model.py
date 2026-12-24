"""MUSE-EI model."""
import torch
import torch.nn as nn
import torch.nn.functional as F

SPECTRUM_LENGTH = 1000


class ResidualMlpEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dims, out_dim):
        super().__init__()
        stages = []
        prev = in_dim
        for width in hidden_dims:
            stages.append(nn.Linear(prev, width))
            stages.append(nn.BatchNorm1d(width))
            stages.append(nn.ReLU())
            stages.append(nn.Identity())
            prev = width
        self.stages = nn.Sequential(*stages)
        self.out = nn.Linear(prev, out_dim)

    def forward(self, counts):
        return self.out(self.stages(counts.to(torch.float32)))


class SpectrumDecoder(nn.Module):
    def __init__(self, latent_dim, anchor_offset=15):
        super().__init__()
        self.anchor_offset = anchor_offset
        self.forward_head = nn.Linear(latent_dim, SPECTRUM_LENGTH)
        self.reverse_head = nn.Linear(latent_dim, SPECTRUM_LENGTH)
        self.gate_head = nn.Linear(latent_dim, SPECTRUM_LENGTH)

    def forward(self, latent, mass):
        positions = torch.arange(SPECTRUM_LENGTH, device=latent.device).unsqueeze(0)
        anchor = (torch.round(mass).long() + self.anchor_offset).clamp(max=SPECTRUM_LENGTH - 1)
        forward = F.relu(self.forward_head(latent))
        indices = anchor.unsqueeze(1) - positions
        valid = (indices >= 0) & (indices < SPECTRUM_LENGTH)
        reverse = F.relu(self.reverse_head(latent))
        reverse = torch.gather(reverse, 1, indices.clamp(0, SPECTRUM_LENGTH - 1))
        reverse = reverse * valid.to(reverse.dtype)
        gate = torch.sigmoid(self.gate_head(latent))
        combined = gate * forward + (1.0 - gate) * reverse
        above = positions > anchor.unsqueeze(1)
        return torch.where(above, torch.zeros_like(combined), combined)


class MultiFingerprintNet(nn.Module):
    def __init__(self, view_bits, latent_dim=3000, encoder_hidden=(3000,) * 4,
                 fusion_hidden=(6000,), anchor_offset=15):
        super().__init__()
        self.encoders = nn.ModuleList(
            [ResidualMlpEncoder(b, tuple(encoder_hidden), latent_dim)
             for b in view_bits]
        )
        self.fusion = self._fusion(latent_dim, fusion_hidden)
        self.spectrum_decoder = SpectrumDecoder(latent_dim, anchor_offset)

    def _fusion(self, latent_dim, fusion_hidden):
        stages, width = [], len(self.encoders) * latent_dim
        for h in fusion_hidden:
            stages += [nn.Linear(width, h), nn.GELU(), nn.Identity()]
            width = h
        stages.append(nn.Linear(width, latent_dim))
        return nn.Sequential(*stages)

    def forward(self, counts_list, mass):
        latents = [e(c) for e, c in zip(self.encoders, counts_list)]
        latent = self.fusion(torch.cat(latents, dim=1))
        return {"spectrum": self.spectrum_decoder(latent, mass)}
