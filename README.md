# MUSE-EI inference release (stage 1)

This stage-1 release contains:

- prediction and retrieval test code for NIST and MoNA;
- NIST17-HO and NIST20-CL test TSV files;
- the open MoNA GC-MS SDF data (`data/MoNA-export-GC-MS_Spectra.sdf`).

Trained weights are not included in this repository; see **Trained weights** below.

It is provided for reviewers and readers to reproduce the paper's prediction and retrieval results. Training code and training details will be released after the article is accepted.

**NIST library spectral data cannot be made public and are not included.** Users must obtain the NIST library data under its license and provide the corresponding spectra/reference files.

## Install

```bash
pip install -r requirements.txt
# or: pip install -e .
```

Tested with Python 3.8, NumPy 1.24.3, PyTorch 2.4.1, RDKit 2024.03.5.

## Trained weights

The trained seed-0 checkpoint is not included in this repository.

Download from Baidu Netdisk:

```text
https://pan.baidu.com/s/1wcl21ecHybRYYs3270tuzA
```

To request the extraction code, open a GitHub issue in this repository and leave your email address. The extraction code will be sent to that email address.

## Files

```text
muse_ei/
  data.py           NIST TSV and spectra loading
  fingerprints.py   fingerprint projection
  model.py          MUSE-EI network
  checkpoint.py     config and checkpoint loading
  predict.py        NIST and MoNA prediction
  external.py       MoNA SDF preprocessing and prediction
  derivatize.py     MoNA structure reconstruction
  retrieval.py      weighted cosine and library loading
  protocols.py      augmented-library retrieval evaluation
configs/muse_ei_default.json
vocab/vocab.pkl
data/
  nist17_ho_smiles.tsv          22,221 query rows
  nist20_cl_smiles.tsv          40,962 query rows
  MoNA-export-GC-MS_Spectra.sdf
LICENSE
requirements.txt
pyproject.toml
```

## Data

The NIST test TSVs are included:

```text
data/nist17_ho_smiles.tsv   columns: inchi_key, smiles, mass_da
data/nist20_cl_smiles.tsv   columns: inchi_key, smiles, mass_da
```

NIST spectra and the NIST reference library are not included. Users must supply licensed NIST data in these formats:

```text
NIST reference library:  TSV with inchi_key, mass_da  +  spectra .npy
NIST17-HO query spectra: spectra .npy aligned with data/nist17_ho_smiles.tsv
NIST20-CL query spectra: spectra .npy aligned with data/nist20_cl_smiles.tsv
```

The included MoNA SDF file is:

```text
data/MoNA-export-GC-MS_Spectra.sdf
```

## Predict

Use `/path/to/NIST/...` for the licensed NIST spectra files:

```bash
python -m muse_ei.predict nist \
  --tsv data/nist17_ho_smiles.tsv \
  --spectra /path/to/NIST/nist17_ho_spectra_int16.npy \
  --vocab vocab/vocab.pkl \
  --checkpoint /path/to/muse_ei_seed0.pt \
  --config configs/muse_ei_default.json \
  --out runs/seed0_pred_nist17ho.npz

python -m muse_ei.predict nist \
  --tsv data/nist20_cl_smiles.tsv \
  --spectra /path/to/NIST/nist20_cl_spectra_int16.npy \
  --vocab vocab/vocab.pkl \
  --checkpoint /path/to/muse_ei_seed0.pt \
  --config configs/muse_ei_default.json \
  --out runs/seed0_pred_nist20cl.npz

python -m muse_ei.predict external \
  --mona-sdf data/MoNA-export-GC-MS_Spectra.sdf \
  --vocab vocab/vocab.pkl \
  --checkpoint /path/to/muse_ei_seed0.pt \
  --config configs/muse_ei_default.json \
  --out runs/seed0_pred_mona.npz
```

## Evaluate retrieval

```bash
python -m muse_ei.protocols --target nist17_ho \
  --pred runs/seed0_pred_nist17ho.npz \
  --reference-tsv /path/to/NIST/nist17_reference_keys.tsv \
  --reference-spectra /path/to/NIST/nist17_reference_spectra_int16.npy \
  --query-tsv data/nist17_ho_smiles.tsv \
  --query-spectra /path/to/NIST/nist17_ho_spectra_int16.npy \
  --out runs/seed0_retrieval_nist17ho.json

python -m muse_ei.protocols --target nist20_cl \
  --pred runs/seed0_pred_nist20cl.npz \
  --reference-tsv /path/to/NIST/nist17_reference_keys.tsv \
  --reference-spectra /path/to/NIST/nist17_reference_spectra_int16.npy \
  --query-tsv data/nist20_cl_smiles.tsv \
  --query-spectra /path/to/NIST/nist20_cl_spectra_int16.npy \
  --out runs/seed0_retrieval_nist20cl.json

python -m muse_ei.protocols --target mona \
  --pred runs/seed0_pred_mona.npz \
  --reference-tsv /path/to/NIST/nist17_reference_keys.tsv \
  --reference-spectra /path/to/NIST/nist17_reference_spectra_int16.npy \
  --mona-sdf data/MoNA-export-GC-MS_Spectra.sdf \
  --vocab vocab/vocab.pkl \
  --out runs/seed0_retrieval_mona.json
```

The MoNA retrieval report contains both the full MoNA-EXT metrics and the
`70eV_EI` subset metrics declared in the paper. The paper-reported 70 eV EI
R@10 is `0.9236` (four-seed mean); the provided seed-0 checkpoint gives a
close seed-0 value (about `0.926`).
