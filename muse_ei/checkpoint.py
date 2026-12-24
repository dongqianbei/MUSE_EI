"""Checkpoint and configuration helpers."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .model import MultiFingerprintNet

_LEGACY_PREFIX = {
    "morgan_encoder": "encoders.0",
    "atompair_encoder": "encoders.1",
    "third_encoder": "encoders.2",
}


def adapt_state_dict(state: dict) -> dict:
    """Map legacy keys to current encoder keys."""
    mapped = {}
    for key, value in state.items():
        new_key = key
        for old, new in _LEGACY_PREFIX.items():
            if key.startswith(old + "."):
                new_key = new + key[len(old):]
                break
        mapped[new_key] = value
    return mapped


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def build_model_from_config(cfg: dict, view_bits: list[int] | None = None) -> MultiFingerprintNet:
    bits = view_bits or cfg["view_bits"]
    return MultiFingerprintNet(
        bits,
        latent_dim=cfg.get("latent", 3000),
        encoder_hidden=tuple(cfg.get("encoder_hidden", (3000,) * 4)),
        fusion_hidden=tuple(cfg.get("fusion_hidden", (6000,))),
        anchor_offset=cfg.get("anchor_offset", 15),
    )


def load_checkpoint(model: torch.nn.Module, path: str | Path, device) -> torch.nn.Module:
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    expected = model.state_dict()
    filtered = {k: v for k, v in adapt_state_dict(state).items() if k in expected}
    missing = set(expected) - set(filtered)
    if missing:
        raise RuntimeError(f"checkpoint is missing model keys: {len(missing)}")
    model.load_state_dict(filtered, strict=True)
    model.to(device)
    model.eval()
    return model
