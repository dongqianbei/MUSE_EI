"""Augmented-library retrieval evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import first_row_per_key, load_nist_data
from .external import load_mona, measured_matrix, screen_mona_fingerprints
from .fingerprints import load_vocab
from .retrieval import TOLERANCE, load_library, weighted_unit

DEFAULT_VOCAB = Path(__file__).resolve().parents[1] / "vocab" / "vocab.pkl"


def rank_library(q_v, q_m, lib_v, lib_m, target, batch_size=512, self_score=None):
    """Compute filtered and unfiltered ranks."""
    q_v = np.asarray(q_v, dtype=np.float32)
    lib_v = np.asarray(lib_v, dtype=np.float32)
    lib_t = np.ascontiguousarray(lib_v.T)
    lm = np.asarray(lib_m, dtype=np.float32)
    qm = np.asarray(q_m, dtype=np.float32)
    target = np.asarray(target, dtype=np.int64)
    threshold = None if self_score is None else np.asarray(self_score, dtype=np.float32)
    ranks = np.empty((len(q_v), 2), dtype=np.int64)
    for start in range(0, len(q_v), batch_size):
        stop = min(start + batch_size, len(q_v))
        scores = q_v[start:stop] @ lib_t
        if threshold is not None:
            higher = scores > threshold[start:stop, None]
        else:
            target_scores = scores[np.arange(stop - start), target[start:stop]]
            higher = scores > target_scores[:, None]
        near = np.abs(lm[None, :] - qm[start:stop, None]) <= TOLERANCE
        own = np.arange(stop - start)
        higher[own, target[start:stop]] = False
        near[own, target[start:stop]] = False
        ranks[start:stop, 0] = 1 + (higher & near).sum(axis=1)
        ranks[start:stop, 1] = 1 + higher.sum(axis=1)
    return ranks


def recall_dict(ranks):
    return {
        "R@1": float((ranks[:, 0] <= 1).mean()),
        "R@5": float((ranks[:, 0] <= 5).mean()),
        "R@10": float((ranks[:, 0] <= 10).mean()),
    }


def _metadata(entry):
    meta = {}
    for item in entry.get("metadata") or []:
        name = str(item.get("name", "")).strip().lower()
        if name and name not in meta:
            meta[name] = item.get("value")
    return meta


def _meta_value(meta, name):
    value = meta.get(name.lower())
    if value is None or str(value).strip().lower() in ("", "none", "nan"):
        return None
    return str(value).strip()


def _ionization_method(meta):
    ion = _meta_value(meta, "ionization")
    instrument = _meta_value(meta, "instrument type")
    if ion:
        value = ion.lower()
        if "electron impact" in value or value == "ei":
            return "EI"
        if "apci" in value:
            return "APCI"
        if value == "fi" or "field ionization" in value:
            return "FI"
        if value == "ci" or "chemical ionization" in value:
            return "CI"
    if instrument:
        value = instrument.upper()
        if "APCI" in value:
            return "APCI"
        if "GC-FI" in value or "FI-" in value or value.startswith("FI"):
            return "FI"
        if "EI" in value:
            return "EI"
        if "CI" in value:
            return "CI"
    return "Unknown"


def _electron_energy(meta):
    value = _meta_value(meta, "ionization energy")
    if value is None:
        return None
    value = value.strip().lower().replace(" ", "")
    if value.endswith("ev"):
        value = value[:-2]
    try:
        return abs(float(value))
    except ValueError:
        return None


def align_predictions(path, query_keys, query_record_ids=None):
    with np.load(path) as data:
        pred = data["pred"].astype(np.float32, copy=False)
        if query_record_ids is not None and "record_id" in data.files:
            pmap = {str(k): i for i, k in enumerate(data["record_id"].astype(str))}
            sel = np.asarray([pmap.get(k, -1) for k in query_record_ids], dtype=np.int64)
        else:
            keys = data["inchi_key"].astype(str)
            pmap = {k: i for i, k in enumerate(keys)}
            sel = np.asarray([pmap.get(k, -1) for k in query_keys], dtype=np.int64)
    out = np.zeros((len(query_keys), pred.shape[1]), dtype=np.float32)
    ok = sel >= 0
    out[ok] = pred[sel[ok]]
    return out, ok


def evaluate_nist(target, pred_path, reference_tsv, reference_spectra,
                  query_tsv, query_spectra, name):
    library = load_library(reference_tsv, reference_spectra)
    ref_v = library["vectors"]
    ref_m = library["mass"].astype(np.float32)
    n_ref = len(library["keys"])

    query = load_nist_data(query_tsv, query_spectra, compute_keys=True)
    q_keys = query["keys"]
    q_pos = {k: i for i, k in enumerate(q_keys.tolist())}
    with np.load(pred_path) as data:
        pkeys = data["inchi_key"].astype(str)
        pred = data["pred"].astype(np.float32, copy=False)
    keep = np.asarray([k in q_pos for k in pkeys], dtype=bool)
    pkeys = pkeys[keep]
    pred = pred[keep]
    rows = np.asarray([q_pos[k] for k in pkeys], dtype=np.int64)
    q_v = weighted_unit(np.sqrt(np.asarray(query["spectra"][rows], dtype=np.float32)))
    q_m = query["mass"][rows].astype(np.float32)
    pred_v = weighted_unit(pred.copy())

    lib_v = np.concatenate([ref_v, pred_v], axis=0)
    lib_m = np.concatenate([ref_m, q_m], axis=0)
    target_col = n_ref + np.arange(len(pkeys), dtype=np.int64)
    self_scores = np.einsum("ij,ij->i", q_v, pred_v)
    ranks = rank_library(q_v, q_m, lib_v, lib_m, target_col,
                         batch_size=1024, self_score=self_scores)
    return {
        "target": "NIST17-HO" if target == "nist17_ho" else "NIST20-CL",
        "model": name,
        "n_queries": int(len(pkeys)),
        "n_reference_library": int(n_ref),
        "n_library": int(len(lib_v)),
        "coverage": float(keep.mean()),
        "mass_filtered": recall_dict(ranks),
        "unfiltered": {"R@10": float((ranks[:, 1] <= 10).mean())},
    }


def evaluate_mona(pred_path, reference_tsv, reference_spectra, mona_sdf, vocab_path, name):
    vocab = load_vocab(vocab_path)
    entries = load_mona(mona_sdf)
    entries, fp_report = screen_mona_fingerprints(entries, vocab)
    keys = np.asarray([e["input_key"] for e in entries], dtype=str)
    record_ids = np.asarray([e["record_id"] for e in entries], dtype=str)
    mass = np.asarray([round(e["exact_mass"]) for e in entries], dtype=np.float32)
    is_70ev = np.asarray([
        _ionization_method(_metadata(e)) == "EI"
        and _electron_energy(_metadata(e)) == 70
        for e in entries
    ], dtype=bool)
    q_v = measured_matrix(entries)

    library = load_library(reference_tsv, reference_spectra)
    ref_keys = library["keys"]
    ref_mass = library["mass"].astype(np.float32)
    ref_vectors = library["vectors"]
    existing = np.isin(keys, ref_keys)
    new_rows = first_row_per_key(keys, ~existing)
    new_keys = keys[new_rows]
    library_keys = np.concatenate([ref_keys, new_keys])
    library_mass = np.concatenate([ref_mass, mass[new_rows]])
    lookup = {k: i for i, k in enumerate(library_keys)}
    target = np.asarray([lookup[k] for k in keys], dtype=np.int64)

    pred_raw, ok = align_predictions(pred_path, keys, record_ids)
    pred_v = weighted_unit(pred_raw.copy())
    lib_v = np.concatenate([ref_vectors, pred_v[new_rows]], axis=0)
    keep = ~existing
    ranks = rank_library(q_v[keep], mass[keep], lib_v, library_mass, target[keep])
    keep_keys = keys[keep]
    mask_70 = is_70ev[keep]
    if mask_70.any():
        ranks_70 = ranks[mask_70]
        metrics_70 = recall_dict(ranks_70)
        unfiltered_70 = float((ranks_70[:, 1] <= 10).mean())
    else:
        metrics_70 = {"R@1": 0.0, "R@5": 0.0, "R@10": 0.0}
        unfiltered_70 = 0.0
    return {
        "target": "MoNA-EXT",
        "model": name,
        "n_screened_spectra": int(len(keys)),
        "n_queries": int(keep.sum()),
        "n_structures": int(len(set(keep_keys))),
        "n_overlap_records": int(existing.sum()),
        "n_overlap_keys": int(len(set(keys[existing]))),
        "n_reference_library": int(len(ref_keys)),
        "n_library": int(len(lib_v)),
        "coverage": float(ok[keep].mean()),
        "mass_filtered": recall_dict(ranks),
        "unfiltered": {"R@10": float((ranks[:, 1] <= 10).mean())},
        "70eV_EI": {
            "n_queries": int(mask_70.sum()),
            "n_structures": int(len(set(keep_keys[mask_70]))),
            "mass_filtered": metrics_70,
            "unfiltered": {"R@10": unfiltered_70},
        },
        "fingerprint_screen": fp_report,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True, choices=("nist17_ho", "nist20_cl", "mona"))
    p.add_argument("--pred", required=True)
    p.add_argument("--name", default="MUSE-EI")
    p.add_argument("--reference-tsv", required=True)
    p.add_argument("--reference-spectra", required=True)
    p.add_argument("--query-tsv", default=None)
    p.add_argument("--query-spectra", default=None)
    p.add_argument("--mona-sdf", default=None)
    p.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.target == "mona":
        if not args.mona_sdf:
            p.error("--mona-sdf is required for --target mona")
        report = evaluate_mona(
            args.pred, args.reference_tsv, args.reference_spectra,
            args.mona_sdf, args.vocab, args.name,
        )
    else:
        if not args.query_tsv or not args.query_spectra:
            p.error("--query-tsv and --query-spectra are required for NIST targets")
        report = evaluate_nist(
            args.target, args.pred, args.reference_tsv, args.reference_spectra,
            args.query_tsv, args.query_spectra, args.name,
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
