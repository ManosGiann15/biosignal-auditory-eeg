"""Tests for the EMD and rest normalisation comparison (M6)."""

import pandas as pd
import pytest

from scripts.switch_ablation import score_file, switch_table

PLAN = {"problems": ["a"], "models": ["logreg"], "features": "all"}
SUBJECTS = [1, 2, 3, 4, 5]


def write_scores(folder, norm, ablation, accuracies):
    """A per-subject score file like the one run_experiment writes."""
    rows = [{"subject": s, "level": level, "accuracy": acc}
            for level in ["window", "recording"] for s, acc in zip(SUBJECTS, accuracies)]
    pd.DataFrame(rows).to_csv(folder / f"a__all__logreg__{norm}__{ablation}.csv", index=False)


def test_one_row_per_switch_and_level(tmp_path):
    write_scores(tmp_path, "rest", "default", [0.5, 0.6, 0.7, 0.4, 0.5])
    write_scores(tmp_path, "rest", "emdon", [0.6, 0.7, 0.8, 0.5, 0.6])   # +0.1 for everyone
    write_scores(tmp_path, "none", "norest", [0.5, 0.6, 0.7, 0.4, 0.5])  # no change

    table = switch_table(tmp_path, PLAN)

    assert len(table) == 4  # 2 switches x 1 problem x 1 model x 2 levels
    emd = table[(table["switch"] == "emd") & (table["level"] == "window")].iloc[0]
    assert emd["mean_diff"] == pytest.approx(0.1)
    assert emd["rank_biserial"] == pytest.approx(1.0)  # every subject improved
    rest = table[(table["switch"] == "rest_normalisation") & (table["level"] == "window")].iloc[0]
    assert rest["mean_diff"] == pytest.approx(0.0)
    assert rest["p_value"] == 1.0


def test_missing_run_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        score_file(tmp_path, "a", "all", "logreg", "emdon")