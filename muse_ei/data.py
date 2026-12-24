"""NIST TSV and spectra loading."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from rdkit import Chem


def first_row_per_key(keys, mask):
    """Select the first row per key within a mask."""
    keys = np.asarray(keys).astype(str)
    rows = np.flatnonzero(np.asarray(mask, dtype=bool))
    if rows.size == 0:
        return np.asarray([], dtype=np.int64)
    order = rows[np.argsort(keys[rows], kind="stable")]
    selected, previous = [], None
    for row in order:
        key = keys[row]
        if key != previous:
            selected.append(int(row))
            previous = key
    return np.asarray(selected, dtype=np.int64)


def smiles_to_inchi_keys(smiles):
    """Generate full standard InChIKeys from SMILES."""
    keys = []
    for value in smiles:
        mol = Chem.MolFromSmiles(str(value))
        keys.append(Chem.MolToInchiKey(mol) if mol is not None else "")
    return np.asarray(keys, dtype=str)


def load_nist_data(tsv_path, spectra_path, compute_keys=False):
    """Load a NIST TSV and its row-aligned spectra file."""
    with open(tsv_path, newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = reader.fieldnames or []
        if "smiles" not in fields or "mass_da" not in fields:
            raise ValueError("TSV must contain smiles and mass_da columns")
        rows = list(reader)
    smiles = np.asarray([row["smiles"].strip() for row in rows], dtype=str)
    mass = np.asarray([int(row["mass_da"]) for row in rows], dtype=np.int64)
    spectra = np.load(spectra_path, mmap_mode="r")
    if spectra.shape[0] != len(smiles):
        raise ValueError("spectra and TSV row counts must match")
    if "inchi_key" in fields:
        keys = np.asarray([row["inchi_key"].strip() for row in rows], dtype=str)
    elif compute_keys:
        keys = smiles_to_inchi_keys(smiles)
    else:
        keys = None
    return {
        "smiles": smiles,
        "mass": mass,
        "spectra": spectra,
        "keys": keys,
    }
