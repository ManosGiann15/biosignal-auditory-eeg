# Brain activity under auditory stimulation

NTUA MasterTEAM, "Biosignal Acquisition and Processing", Assignment #4.

Project skeleton: each member implements their own module. Read `CLAUDE.md` first (task, methodology,
dataset pitfalls, interfaces between modules).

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
