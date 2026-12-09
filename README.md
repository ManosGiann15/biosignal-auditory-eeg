# Brain activity under auditory stimulation

NTUA MasterTEAM, "Biosignal Acquisition and Processing", Assignment #4.

Project skeleton: each member implements their own module. Read `CLAUDE.md` first (task, methodology,
dataset pitfalls, interfaces between modules).


## Check the python version 

python3 --version



## Setup

```
python -m venv .venv
.venv\Scripts\activate        # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Data: [PhysioNet auditory-eeg 1.0.0](https://physionet.org/content/auditory-eeg/1.0.0/). Put it in `data/raw/`
(ignored by git).

## Layout

| Path | Content | Owner |
|---|---|---|
| `src/data/` | download and loading | TBD |
| `src/preprocess/` | filtering, EMD, windowing | TBD |
| `src/features/` | spectral, statistical, connectivity features | TBD |
| `src/models/` | sklearn pipelines and grids | TBD |
| `src/evaluate/` | subject-wise CV, metrics, statistics | TBD |
| `configs/`, `notebooks/`, `results/`, `tests/` | shared | TBD |





## Synthetic development data (D1)

Synthetic fixtures allow team members to develop their
modules independently of the real EEG preprocessing pipeline.

### Installation

```bash
python -m pip install -r requirements.txt
```

### Generate synthetic data

```bash
python scripts/generate_stubs.py
```

### Generated outputs

All synthetic files are stored in data/stub/.

- Synthetic EEG signal: (4, 24000)
- Windowed EEG signal: (59, 4, 800)
- Feature table: (1200, 175)
- Random predictions for problems A, B and C
- Random per-subject evaluation metrics

The generator uses a fixed random seed of 42.

All generated values are artificial. Metrics are not
calculated from the predictions. These files are intended
only for software development and testing.
