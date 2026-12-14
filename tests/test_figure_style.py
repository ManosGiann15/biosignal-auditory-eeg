"""Tests for the shared figure style (task M1)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pytest
import yaml 


from src import figure_style as fs


def test_style_file_applies():
    fs.use_style()
    assert plt.rcParams["savefig.dpi"] == 300
    assert plt.rcParams["font.size"] == 9
    assert not plt.rcParams["axes.spines.top"]
    plt.style.use("default")


def test_every_experiment_has_colour_and_label():
    for experiment in [1, 2, 5, 6, 7, 8, 9, 10]:
        assert mcolors.is_color_like(fs.experiment_color(experiment))
        assert fs.experiment_label(experiment)
    assert fs.experiment_label(8) == "Native song, bone conduction"


def test_colours_have_one_meaning():
    """No colour is used for two different conditions or conduction methods."""
    colours = list(fs.CONDITION_COLORS.values()) + list(fs.CONDUCTION_COLORS.values())
    as_hex = [mcolors.to_hex(c) for c in colours]
    assert len(as_hex) == len(set(as_hex))


def test_chance_levels():
    assert fs.CHANCE_LEVELS["a"] == pytest.approx(0.5)
    assert fs.CHANCE_LEVELS["b"] == pytest.approx(1 / 3)
    assert fs.CHANCE_LEVELS["c"] == pytest.approx(1 / 3)


def test_save_figure_writes_300_dpi(tmp_path):
    fs.use_style()
    fig, ax = plt.subplots(figsize=(2, 1))
    ax.plot([0, 1], [0, 1])
    fs.add_chance_line(ax, "b")
    paths = fs.save_figure(fig, "test", folder=tmp_path, formats=("png", "pdf"), close=True)
    plt.style.use("default")

    assert [p.suffix for p in paths] == [".png", ".pdf"]
    assert all(p.exists() for p in paths)
    height, width = mpimg.imread(paths[0]).shape[:2]
    # 2 x 1 inch at 300 dpi; bbox "tight" trims a little, so allow some slack.
    assert width > 450 and height > 200



def test_every_model_has_its_own_marker_and_a_label():
    """Every classifier in configs/default.yaml can be drawn and told apart."""
    config = yaml.safe_load((fs.ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    for model in config["models"]:
        assert model in fs.MODEL_MARKERS
        assert model in fs.MODEL_LABELS
    markers = list(fs.MODEL_MARKERS.values())
    assert len(markers) == len(set(markers))

    