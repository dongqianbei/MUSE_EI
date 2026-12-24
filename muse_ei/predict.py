"""Predict spectra with a MUSE-EI checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .checkpoint import build_model_from_config, load_checkpoint, load_config
from .data import load_nist_data
from .external import load_mona, predict_entries, screen_mona_fingerprints
from .fingerprints import load_vocab, project_smiles

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "muse_ei_default.json"
DEFAULT_VOCAB = Path(__file__).resolve().parents[1] / "vocab" / "vocab.pkl"


@torch.no_grad()
def predict_rows(model, views, mass, rows, device, batch_size=512):
    model.eval()
    out = np.zeros((len(rows), 1000), dtype=np.float32)
    for start in range(0, len(rows), batch_size):
        idx = torch.from_numpy(np.asarray(rows[start:start + batch_size])).to(device)
        out[start:start + len(idx)] = model(
            [v[idx] for v in views], mass[idx].to(torch.float32)
        )["spectrum"].cpu().numpy()
    return out


def predict_nist(args):
    device = torch.device(args.device)
    loaded = load_nist_data(args.tsv, args.spectra, compute_keys=True)
    vocab = load_vocab(args.vocab)
    morgan, atompair, rdpath = project_smiles(loaded["smiles"], vocab)
    keep = morgan.any(axis=1) & atompair.any(axis=1)
    if not keep.all():
        morgan = morgan[keep]
        atompair = atompair[keep]
        rdpath = rdpath[keep]
    mass = loaded["mass"][keep]
    keys = loaded["keys"][keep]
    cfg = load_config(args.config)
    model = build_model_from_config(cfg)
    load_checkpoint(model, args.checkpoint, device)
    views_t = [
        torch.from_numpy(morgan).to(device),
        torch.from_numpy(atompair).to(device),
        torch.from_numpy(rdpath).to(device),
    ]
    mass_t = torch.from_numpy(mass).to(device)
    rows = np.arange(len(mass))
    pred = predict_rows(model, views_t, mass_t, rows, device, args.batch_size)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        inchi_key=keys.astype("S27"),
        mw=mass.astype(np.int32),
        pred=pred,
        rows=np.asarray(np.flatnonzero(keep), dtype=np.int64),
    )
    print("wrote", out, pred.shape)


def predict_external(args):
    device = torch.device(args.device)
    cfg = load_config(args.config)
    model = build_model_from_config(cfg)
    load_checkpoint(model, args.checkpoint, device)
    vocab = load_vocab(args.vocab)
    entries = load_mona(args.mona_sdf)
    entries, fp_report = screen_mona_fingerprints(entries, vocab)
    print("MoNA fingerprint screen:", fp_report)
    pred, mass = predict_entries(model, entries, vocab, device, args.batch_size)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        record_id=np.asarray([e["record_id"] for e in entries], dtype=str),
        inchi_key=np.asarray([e["input_key"] for e in entries], dtype=str),
        mass=mass.astype(np.int32),
        pred=pred,
    )
    print("wrote", out, pred.shape)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    q = sub.add_parser("nist")
    q.add_argument("--tsv", required=True)
    q.add_argument("--spectra", required=True)
    q.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    q.add_argument("--checkpoint", required=True)
    q.add_argument("--config", default=str(DEFAULT_CONFIG))
    q.add_argument("--batch-size", type=int, default=512)
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    q.add_argument("--out", required=True)
    q = sub.add_parser("external")
    q.add_argument("--mona-sdf", required=True)
    q.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    q.add_argument("--checkpoint", required=True)
    q.add_argument("--config", default=str(DEFAULT_CONFIG))
    q.add_argument("--batch-size", type=int, default=512)
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    q.add_argument("--out", required=True)
    args = p.parse_args()
    if args.mode == "nist":
        predict_nist(args)
    else:
        predict_external(args)


if __name__ == "__main__":
    main()
