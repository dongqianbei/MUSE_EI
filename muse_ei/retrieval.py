"""Weighted similarity and library helpers."""
from __future__ import annotations

import csv

import numpy as np

TOLERANCE = 5.0


def weighted_unit(vectors: np.ndarray) -> np.ndarray:
    """Apply mass weights and L2 normalization."""
    vectors = np.asarray(vectors, dtype=np.float32) * np.arange(
        1, vectors.shape[1] + 1, dtype=np.float32
    )
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.divide(vectors, norms, out=vectors, where=norms > 0)
    return vectors


def load_library(tsv_path, spectra_path) -> dict:
    """Load the measured reference library."""
    with open(tsv_path, newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = list(reader)
    keys = np.asarray([row["inchi_key"].strip() for row in rows], dtype=str)
    mass = np.asarray([int(row["mass_da"]) for row in rows], dtype=np.int64)
    spectra = np.load(spectra_path, mmap_mode="r")
    if spectra.shape[0] != len(keys):
        raise ValueError("spectra and reference TSV row counts must match")
    raw = np.asarray(spectra, dtype=np.float32)
    return {
        "vectors": weighted_unit(np.sqrt(raw)),
        "keys": keys,
        "mass": mass,
    }
