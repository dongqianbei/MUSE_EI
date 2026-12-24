"""Construct derivatized structures for MoNA records."""
from __future__ import annotations

import re
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

TMS_EXACT = 72.03953
MEOX_EXACT = 29.02657
TBDMS_EXACT = 114.08650
TMS_AVG = 72.182
MEOX_AVG = 29.042
TBDMS_AVG = 114.263


def _meta_dict(metadata: Any) -> dict:
    if isinstance(metadata, dict):
        return {str(k).strip().lower(): v for k, v in metadata.items()}
    out: dict[str, Any] = {}
    for md in metadata or []:
        if not isinstance(md, dict):
            continue
        name = str(md.get("name", "")).strip().lower()
        if name:
            out.setdefault(name, md.get("value"))
    return out


def carbonyl_sites(mol: Chem.Mol) -> list[tuple[int, int]]:
    """Find carbonyl sites."""
    out = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6:
            continue
        oxygen = None
        for bond in atom.GetBonds():
            if bond.GetBondType() == Chem.BondType.DOUBLE:
                nbr = bond.GetOtherAtom(atom)
                if nbr.GetAtomicNum() == 8:
                    oxygen = nbr.GetIdx()
                    break
        if oxygen is None:
            continue
        ok = True
        for bond in atom.GetBonds():
            nbr = bond.GetOtherAtom(atom)
            if bond.GetBondType() == Chem.BondType.DOUBLE:
                continue
            if nbr.GetAtomicNum() not in (6, 1):
                ok = False
                break
        if ok:
            out.append((atom.GetIdx(), oxygen))
    return out


def lactol_sites(mol: Chem.Mol) -> list[tuple[int, int, int]]:
    """Find cyclic hemiacetal sites."""
    out = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6 or not atom.IsInRing():
            continue
        oxygens = [
            b.GetOtherAtom(atom)
            for b in atom.GetBonds()
            if b.GetOtherAtom(atom).GetAtomicNum() == 8
            and b.GetBondType() == Chem.BondType.SINGLE
        ]
        if len(oxygens) < 2:
            continue
        ring_o = [o for o in oxygens if o.IsInRing()]
        exo_o = [o for o in oxygens if not o.IsInRing()]
        if not ring_o or not exo_o:
            continue
        if exo_o[0].GetTotalNumHs() <= 0:
            continue
        out.append((atom.GetIdx(), ring_o[0].GetIdx(), exo_o[0].GetIdx()))
    return out


def open_lactol(mol: Chem.Mol) -> tuple[Chem.Mol, int]:
    """Open cyclic hemiacetals."""
    sites = lactol_sites(mol)
    if not sites:
        return mol, 0
    rw = Chem.RWMol(mol)
    for carbon_idx, ring_o_idx, exo_o_idx in sites:
        rw.RemoveBond(carbon_idx, ring_o_idx)
        bond = rw.GetBondBetweenAtoms(carbon_idx, exo_o_idx)
        if bond is None:
            continue
        bond.SetBondType(Chem.BondType.DOUBLE)
        exo = rw.GetAtomWithIdx(exo_o_idx)
        exo.SetNumExplicitHs(0)
        exo.SetNoImplicit(True)
        ring_o = rw.GetAtomWithIdx(ring_o_idx)
        ring_o.SetNoImplicit(False)
    try:
        opened = rw.GetMol()
        Chem.SanitizeMol(opened)
        return opened, len(sites)
    except Exception:
        return mol, 0


def active_h_sites(mol: Chem.Mol) -> list[tuple[int, int, int, int]]:
    """Find active heteroatom sites."""
    out = []
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z not in (7, 8, 16):
            continue
        n_h = atom.GetTotalNumHs()
        if n_h <= 0:
            continue
        if z == 8:
            priority = 1
            for bond in atom.GetBonds():
                nbr = bond.GetOtherAtom(atom)
                if nbr.GetAtomicNum() != 6:
                    continue
                if any(
                    bb.GetBondType() == Chem.BondType.DOUBLE
                    and bb.GetOtherAtom(nbr).GetAtomicNum() == 8
                    for bb in nbr.GetBonds()
                ):
                    priority = 0
                    break
        elif z == 16:
            priority = 2
        else:
            priority = 3
        out.append((priority, atom.GetIdx(), n_h, z))
    out.sort()
    return out


def _add_silyl(rw: Chem.RWMol, idx: int, kind: str) -> bool:
    atom = rw.GetAtomWithIdx(idx)
    n_h = atom.GetTotalNumHs()
    if n_h <= 0:
        return False
    atom.SetNumExplicitHs(max(0, n_h - 1))
    atom.SetNoImplicit(True)
    si_idx = rw.AddAtom(Chem.Atom(14))
    rw.AddBond(idx, si_idx, Chem.BondType.SINGLE)
    if kind == "TMS":
        for _ in range(3):
            c_idx = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(si_idx, c_idx, Chem.BondType.SINGLE)
    elif kind == "TBDMS":
        for _ in range(2):
            c_idx = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(si_idx, c_idx, Chem.BondType.SINGLE)
        tert = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(si_idx, tert, Chem.BondType.SINGLE)
        for _ in range(3):
            c_idx = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(tert, c_idx, Chem.BondType.SINGLE)
    return True


def _parse_counts(meta: dict, parent_mol: Chem.Mol) -> tuple[dict, dict, float | None]:
    """Parse derivatization counts."""
    dt = meta.get("derivatization type")
    comment = str(meta.get("comment") or "")
    dt_s = "" if dt is None else str(dt).strip()
    dt_l = dt_s.lower()
    text = (dt_l + " " + comment.lower())

    has_type = bool(dt_l) and dt_l not in ("none", "no", "none - neat")
    counts = {"tms": 0, "meox": 0, "tbdms": 0}
    requested_labels: dict[str, str] = {}

    def parse_group(pattern: str, key: str, token: str):
        match = re.search(pattern, dt_l)
        if match:
            counts[key] = int(match.group(1))
        elif token in dt_l:
            counts[key] = -1
            requested_labels[key] = dt_s

    if has_type:
        parse_group(r"(\d+)\s*tms", "tms", "tms")
        if counts["tms"] == 0 and "trimethylsilyl" in dt_l:
            counts["tms"] = -1
            requested_labels["tms"] = dt_s
        if counts["tms"] == 0 and "mstfa" in dt_l:
            counts["tms"] = -1
            requested_labels["tms"] = dt_s
        parse_group(r"(\d+)\s*meox", "meox", "meox")
        if counts["meox"] == 0 and "methoxyamine" in dt_l:
            counts["meox"] = -1
            requested_labels["meox"] = dt_s
        parse_group(r"(\d+)\s*tbdms", "tbdms", "tbdms")
    else:
        if "meox" in text or "methoxyamine" in text:
            counts["meox"] = -1
            requested_labels["meox"] = "comment"
        if "tms" in text or "mstfa" in text or "silyl" in text:
            counts["tms"] = -1
            requested_labels["tms"] = "comment"
        if "tbdms" in text:
            counts["tbdms"] = -1
            requested_labels["tbdms"] = "comment"

    detected = has_type or any(v != 0 for v in counts.values())
    if not detected:
        return counts, requested_labels, None

    dm = meta.get("derivatization mass")
    mass_value = None
    if dm is not None and str(dm).strip() not in ("", "None", "#REF!"):
        try:
            mass_value = float(str(dm).strip())
        except Exception:
            mass_value = None

    if mass_value is not None and any(v < 0 for v in counts.values()):
        p_exact = float(Descriptors.ExactMolWt(parent_mol))
        p_avg = float(Descriptors.MolWt(parent_mol))
        best = None
        found = None
        for tms in (range(0, 25) if counts["tms"] < 0 else [counts["tms"]]):
            for meox in (range(0, 10) if counts["meox"] < 0 else [counts["meox"]]):
                for tbd in (range(0, 8) if counts["tbdms"] < 0 else [counts["tbdms"]]):
                    cand_exact = TMS_EXACT * tms + MEOX_EXACT * meox + TBDMS_EXACT * tbd
                    cand_avg = TMS_AVG * tms + MEOX_AVG * meox + TBDMS_AVG * tbd
                    err = min(
                        abs(p_exact + cand_exact - mass_value),
                        abs(p_avg + cand_avg - mass_value),
                    )
                    if best is None or err < best[0]:
                        best = (err, tms, meox, tbd)
                    if err < 1.5:
                        found = (tms, meox, tbd)
                        break
                if found:
                    break
            if found:
                break
        if found and best is not None and best[0] <= 2.1:
            counts = {"tms": found[0], "meox": found[1], "tbdms": found[2]}
        elif counts["tms"] < 0 and "tms" in requested_labels and counts["tms"] < 0:
            pass
    return counts, requested_labels, mass_value


def apply_derivatization(
    mol: Chem.Mol,
    metadata: Any,
    *,
    derivatize: bool = True,
) -> tuple[Chem.Mol | None, dict]:
    """Return a derivatized molecule and metadata."""
    meta = _meta_dict(metadata)
    empty = {"detected": False, "applied": False}
    if not derivatize:
        return mol, empty

    counts, labels, mass_value = _parse_counts(meta, mol)
    dt = meta.get("derivatization type")
    dt_l = "" if dt is None else str(dt).strip().lower()
    comment = str(meta.get("comment") or "")
    text = dt_l + " " + comment.lower()
    detected = bool(dt_l and dt_l not in ("none", "no", "none - neat"))
    detected = detected or any(
        token in text for token in ("tms", "mstfa", "silyl", "meox", "methoxyamine", "tbdms")
    )
    if not detected:
        return mol, empty

    info: dict = {
        "detected": True,
        "applied": False,
        "reconstruction_complete": False,
        "counts_unspecified": bool(labels),
        "derivatization_type": None if dt is None else str(dt),
        "derivatization_mass": mass_value,
        "requested": dict(counts),
        "requested_labels": labels,
    }

    parent_mol = mol
    m0 = mol
    opened = 0
    if counts["meox"] != 0 and not carbonyl_sites(mol):
        m0, opened = open_lactol(mol)
    rw = Chem.RWMol(m0)

    carbons = carbonyl_sites(m0)
    meox_unspecified = counts["meox"] < 0
    meox_requested = len(carbons) if meox_unspecified else int(counts["meox"])
    if meox_requested > len(carbons):
        info["opened_lactol"] = opened
        info["meox_requested"] = int(meox_requested)
        info["meox_applied"] = int(len(carbons))
        info["error"] = "insufficient_MEOX_sites"
        return None, info
    meox_applied = meox_requested
    for _, oxygen_idx in carbons[:meox_applied]:
        rw.GetAtomWithIdx(oxygen_idx).SetAtomicNum(7)
        new_o = rw.AddAtom(Chem.Atom(8))
        new_c = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(oxygen_idx, new_o, Chem.BondType.SINGLE)
        rw.AddBond(new_o, new_c, Chem.BondType.SINGLE)

    info["opened_lactol"] = opened
    info["meox_requested"] = int(meox_requested)
    info["meox_applied"] = int(meox_applied)

    for kind, key, n_req in (
        ("TMS", "tms", counts["tms"]),
        ("TBDMS", "tbdms", counts["tbdms"]),
    ):
        if n_req == 0:
            info[f"{key}_requested"] = 0
            info[f"{key}_applied"] = 0
            continue
        tmp = rw.GetMol()
        try:
            Chem.SanitizeMol(tmp)
        except Exception:
            pass
        sites = active_h_sites(tmp)
        capacity = sum(s[2] for s in sites)
        unspecified = n_req < 0
        requested = capacity if unspecified else int(n_req)
        if requested > capacity:
            info[f"{key}_requested"] = int(requested)
            info[f"{key}_applied"] = int(capacity)
            info["error"] = f"insufficient_{kind}_sites"
            return None, info
        applied = requested
        remaining = applied
        for _, atom_idx, n_h, _ in sites:
            if remaining <= 0:
                break
            take = min(n_h, remaining)
            for _ in range(take):
                _add_silyl(rw, atom_idx, kind)
                remaining -= 1
        info[f"{key}_requested"] = int(requested)
        info[f"{key}_applied"] = int(applied)

    try:
        out = rw.GetMol()
        Chem.SanitizeMol(out)
    except Exception as exc:
        info["error"] = str(exc)
        return None, info

    info["applied"] = True
    info["reconstruction_complete"] = True
    return out, info
