"""MoNA SDF preprocessing and external prediction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from .derivatize import apply_derivatization
from .fingerprints import WIDTHS, project_molecules
from .model import SPECTRUM_LENGTH

RDLogger.DisableLog("rdApp.*")

MONA_MAX_MASS = 1000.0


def _sdf_properties(record: str) -> tuple[str, dict]:
    """Return (molblock, properties) from one MoNA SDF record."""
    lines = record.splitlines()
    try:
        end = lines.index("M  END")
    except ValueError:
        return "", {}
    molblock = "\n".join(lines[:end + 1]) + "\n"
    props = {}
    i = end + 1
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith(">") and "<" in line and ">" in line:
            name = line[line.find("<") + 1:line.rfind(">")].strip()
            i += 1
            values = []
            while i < len(lines):
                nxt = lines[i].strip()
                if nxt.startswith(">") and "<" in nxt and ">" in nxt:
                    break
                values.append(lines[i])
                i += 1
            while values and not values[0].strip():
                values.pop(0)
            while values and not values[-1].strip():
                values.pop()
            props[name] = "\n".join(values)
        else:
            i += 1
    return molblock, props


def _read_mona_sdf_records(path: str | Path) -> list[dict]:
    """Parse MoNA SDF records."""
    with open(path, errors="replace") as f:
        text = f.read()
    records = []
    for idx, block in enumerate(text.split("$$$$")):
        if idx > 0:
            if block.startswith("\r\n"):
                block = block[2:]
            elif block.startswith("\n"):
                block = block[1:]
        if "M  END" not in block:
            continue
        molblock, props = _sdf_properties(block)
        if not molblock:
            continue
        comment = props.get("COMMENT", "")
        metadata = []
        for line in comment.splitlines():
            if "=" in line:
                name, value = line.split("=", 1)
                metadata.append({"name": name.strip(), "value": value.strip()})
        for name in ("INSTRUMENT TYPE", "ION MODE", "SPECTRUM TYPE"):
            value = str(props.get(name, "")).strip()
            if value:
                metadata.append({"name": name.lower(), "value": value})
        peaks = []
        for line in props.get("MASS SPECTRAL PEAKS", "").replace(",", " ").splitlines():
            tok = line.split()
            if len(tok) < 2:
                continue
            try:
                peaks.append(f"{float(tok[0])}:{float(tok[1])}")
            except ValueError:
                continue
        records.append({
            "id": str(props.get("ID", "")).strip(),
            "compound": [{
                "inchiKey": str(props.get("INCHIKEY", "")).strip(),
                "molFile": molblock,
                "names": [{"name": props.get("NAME", "")}],
            }],
            "metaData": metadata,
            "spectrum": " ".join(peaks),
        })
    return records


def _process_mona_records(records: list[dict]) -> list[dict]:
    """Process MoNA records for prediction."""
    out = []
    for rec in records:
        comps = rec.get("compound") or []
        if not comps:
            continue
        comp = comps[0]
        parent_key, block = comp.get("inchiKey"), comp.get("molFile")
        if not parent_key or not block:
            continue
        parent_mol = Chem.MolFromMolBlock(block, sanitize=True, removeHs=True)
        if parent_mol is None:
            continue
        parent_mass = float(Descriptors.ExactMolWt(parent_mol))
        mz, it = [], []
        for tok in (rec.get("spectrum") or "").split():
            if ":" not in tok:
                continue
            a, b = tok.split(":", 1)
            try:
                m, intensity = float(a), float(b)
            except ValueError:
                continue
            if 1 <= m <= SPECTRUM_LENGTH and intensity > 0:
                mz.append(m)
                it.append(intensity)
        if not mz:
            continue
        mz = np.asarray(mz, dtype=np.float64)
        it = np.asarray(it, dtype=np.float64)
        metadata = rec.get("metaData") or []
        mol, deriv_info = apply_derivatization(parent_mol, metadata, derivatize=True)
        if mol is None:
            continue
        input_smiles = Chem.MolToSmiles(mol)
        mol_mass = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(input_smiles)))
        if mol_mass > MONA_MAX_MASS:
            continue
        input_key = Chem.MolToInchiKey(Chem.MolFromSmiles(input_smiles))
        if not input_key:
            continue
        idx = len(out)
        mona_id = str(rec.get("id") or "")
        record_id = f"{idx}:{mona_id}"
        out.append({
            "input_key": input_key,
            "parent_key": str(parent_key).strip(),
            "record_id": record_id,
            "mona_id": mona_id,
            "smiles": input_smiles,
            "mol": mol,
            "exact_mass": mol_mass,
            "parent_smiles": Chem.MolToSmiles(parent_mol),
            "parent_exact_mass": parent_mass,
            "derivatization": deriv_info,
            "mz": mz,
            "intensity": it,
            "name": str((comp.get("names") or [{}])[0].get("name", "")),
            "metadata": metadata,
        })
    return out


def load_mona(path: str | Path) -> list[dict]:
    """Load and preprocess a MoNA SDF file."""
    path = Path(path)
    if path.suffix.lower() != ".sdf":
        raise ValueError("MoNA input must be an SDF file")
    return _process_mona_records(_read_mona_sdf_records(path))


def screen_mona_fingerprints(entries: list[dict], vocab: dict,
                             batch_size: int = 512) -> tuple[list[dict], dict]:
    """Remove entries with empty fingerprint projections."""
    kept: list[dict] = []
    n_exception = 0
    n_empty_ma = 0
    n_empty_rdpath_kept = 0
    for start in range(0, len(entries), batch_size):
        batch = entries[start:start + batch_size]
        valid = [True] * len(batch)
        try:
            morgan, atompair, rdpath = project_molecules(
                [e["smiles"] for e in batch], vocab
            )
        except Exception:
            morgan = np.zeros((len(batch), WIDTHS["morgan"]), dtype=np.uint8)
            atompair = np.zeros((len(batch), WIDTHS["atompair"]), dtype=np.uint8)
            rdpath = np.zeros((len(batch), WIDTHS["rdpath"]), dtype=np.uint8)
            for i, entry in enumerate(batch):
                try:
                    mi, ai, pi = project_molecules([entry["smiles"]], vocab)
                except Exception:
                    valid[i] = False
                    continue
                morgan[i], atompair[i], rdpath[i] = mi[0], ai[0], pi[0]
        for i, entry in enumerate(batch):
            if not valid[i]:
                n_exception += 1
                continue
            if not (morgan[i].any() and atompair[i].any()):
                n_empty_ma += 1
                continue
            if not rdpath[i].any():
                n_empty_rdpath_kept += 1
            kept.append(entry)
    report = {
        "n_input": len(entries),
        "n_kept": len(kept),
        "n_fingerprint_exceptions": n_exception,
        "n_empty_morgan_or_atompair": n_empty_ma,
        "n_empty_rdpath_kept": n_empty_rdpath_kept,
    }
    return kept, report


def measured_matrix(entries: list[dict]) -> np.ndarray:
    """Convert measured spectra to weighted square-root scale."""
    spectra = np.zeros((len(entries), SPECTRUM_LENGTH), dtype=np.float32)
    for row, e in enumerate(entries):
        idx = np.clip(np.round(e["mz"]).astype(int), 0, SPECTRUM_LENGTH - 1)
        np.add.at(spectra[row], idx, e["intensity"])
        peak = spectra[row].max()
        if peak > 0:
            spectra[row] *= 999.0 / peak
    from .retrieval import weighted_unit
    return weighted_unit(np.sqrt(spectra))


def project_entries(entries: list[dict], vocab: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project entries to fingerprint views."""
    return project_molecules([e["smiles"] for e in entries], vocab)


def predict_entries(model, entries: list[dict], vocab: dict, device,
                    batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Predict spectra for external entries."""
    import torch

    morgan, atompair, rdpath = project_entries(entries, vocab)
    mass = np.asarray([round(e["exact_mass"]) for e in entries], dtype=np.float64)
    pred = np.zeros((len(entries), SPECTRUM_LENGTH), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(entries), batch_size):
            stop = min(start + batch_size, len(entries))
            out = model(
                [
                    torch.from_numpy(morgan[start:stop]).to(device).float(),
                    torch.from_numpy(atompair[start:stop]).to(device).float(),
                    torch.from_numpy(rdpath[start:stop]).to(device).float(),
                ],
                torch.from_numpy(mass[start:stop]).to(device).float(),
            )["spectrum"]
            pred[start:stop] = out.cpu().numpy()
    return pred, mass
