"""Layout check and noise-floor plans (numpy only)."""

import numpy as np

from experiments.facility import plan
from macs import config as CFG


def test_layout_zero_keeps_published_name():
    assert CFG.env_name("islands") == "Islands 24x24"
    assert CFG.env_name("islands", 0) == "Islands 24x24"
    assert CFG.env_name("islands", 2) == "Islands 24x24 L2"


def test_layouts_plan_labels_and_maps():
    runs = plan("layouts", [6], [1, 2], modes=["MACS", "VDN"],
                time_obs=True)
    assert len(runs) == len(CFG.LAYOUT_SEEDS) * 2 * 2
    assert len({r.label for r in runs}) == len(runs)
    demand = {}
    for r in runs:
        env = r.factory(seed=0)
        env.reset()
        demand[r.env_name] = env.F.d.copy()
    maps = list(demand.values())
    assert len(maps) == len(CFG.LAYOUT_SEEDS)
    for i in range(len(maps)):
        for j in range(i + 1, len(maps)):
            assert not np.array_equal(maps[i], maps[j])


def test_clipnoise_plan_has_no_reach_arm():
    runs = plan("clipnoise", [4], [1], time_obs=True)
    assert sorted((r.mode, r.clip) for r in runs) == [
        ("MACS", "none"), ("MACS-CLIP", "budget")]
