"""Frozen-vocabulary fingerprint projection."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

WIDTHS = {"morgan": 6551, "atompair": 2048, "rdpath": 13402}
SATURATION = 255
DEFAULT_RADII = (0, 1, 2, 3)


def load_vocab(path: str | Path) -> dict:
    """Load fingerprint vocabulary."""
    with open(path, "rb") as handle:
        vocab = pickle.load(handle)
    for name, width in WIDTHS.items():
        if name not in vocab:
            raise ValueError(f"vocab is missing view {name!r}")
        for code, slots in vocab[name].items():
            if isinstance(slots, int):
                slots = [slots]
            if any(not (0 <= s < width) for s in slots):
                raise ValueError(f"vocab {name!r} has an out-of-range slot")
    return vocab


def _as_mol(item):
    if isinstance(item, Chem.Mol):
        return item
    return Chem.MolFromSmiles(str(item))


def project_molecules(
    molecules: Sequence,
    vocab: dict,
    radii: Sequence[int] = DEFAULT_RADII,
    saturation: int = SATURATION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project molecules into three fingerprint views."""
    n = len(molecules)
    morgan = np.zeros((n, WIDTHS["morgan"]), dtype=np.uint8)
    atompair = np.zeros((n, WIDTHS["atompair"]), dtype=np.uint8)
    rdpath = np.zeros((n, WIDTHS["rdpath"]), dtype=np.uint8)
    v_m, v_a, v_p = vocab["morgan"], vocab["atompair"], vocab["rdpath"]
    gens = {r: rdFingerprintGenerator.GetMorganGenerator(radius=r) for r in radii}
    ap_gen = rdFingerprintGenerator.GetAtomPairGenerator()
    path_gen = rdFingerprintGenerator.GetRDKitFPGenerator(
        fpSize=2**31 - 1, maxPath=5
    )
    for row, item in enumerate(molecules):
        mol = _as_mol(item)
        if mol is None:
            continue
        inc = {
            r: gens[r].GetSparseCountFingerprint(mol).GetNonzeroElements()
            for r in radii
        }
        for r in radii:
            previous = inc.get(r - 1, {}) if r else {}
            for code, count in inc[r].items():
                if code in previous:
                    continue
                for slot in v_m.get(code, ()):
                    morgan[row, slot] = min(int(count), saturation)
        for code, count in ap_gen.GetSparseCountFingerprint(mol).GetNonzeroElements().items():
            for slot in v_a.get(code, ()):
                atompair[row, slot] = min(int(count), saturation)
        for code in path_gen.GetSparseCountFingerprint(mol).GetNonzeroElements():
            for slot in v_p.get(code, ()):
                rdpath[row, slot] = 1
    return morgan, atompair, rdpath


def project_smiles(smiles: Sequence[str], vocab: dict, **kwargs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convenience wrapper for SMILES strings."""
    return project_molecules(smiles, vocab, **kwargs)



