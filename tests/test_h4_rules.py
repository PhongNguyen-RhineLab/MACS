"""
The order-averaging arms of family H4: fixed-order marginal (FIX), one-sample
permutation credit (MC1) and equal split (EQ).

FIX and MC1 are admissible (efficient and inside the [DR, LOCAL] bracket) at
every step and every draw; MC1 is unbiased for Shapley credit; EQ is
efficient but pays null agents. The batch tests pin the H4 run plan: three
arms, the suites of the paper's H4 family, and the log folders where the
MACS runs they pair with already live.
"""

import numpy as np
import pytest

from macs import credits as C
from macs import shapley
from macs.envs import SaturatingCoverageEnv
from macs.envs.facility import FacilityLocationF
from scripts import run_batch as RB


# Same random steps and objectives as tests/test_interpolated.py, copied
# rather than imported: `tests` is not a package, and on hosts where an
# installed distribution ships a top-level `tests` package (Colab), an import
# of tests.test_interpolated resolves there and fails.
def _random_step(F, size, k, rng, radius=1, n_cov=20):
    S = np.zeros((size, size), bool)
    idx = rng.choice(size * size, n_cov, replace=False)
    S.flat[idx] = True
    patches = []
    for _ in range(k):
        x, y = rng.integers(0, size, 2)
        m = np.zeros((size, size), bool)
        m[max(0, x - radius):x + radius + 1,
          max(0, y - radius):y + radius + 1] = True
        patches.append(m)
    return {"S_prev": S, "patches": patches}


def _objectives():
    yield "facility", FacilityLocationF(12, rho=3.0), 12
    sat = SaturatingCoverageEnv(k=3, size=12, horizon=10, patch=1, region=4,
                                cap_frac=0.5, seed=0)
    yield "saturating", sat.F, 12
    yield "modular", (lambda m: float(m.sum())), 12


@pytest.mark.parametrize("mode", ["FIX", "MC1"])
@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_order_rules_are_admissible(mode, k):
    rng = np.random.default_rng(100 + k)
    for name, F, size in _objectives():
        for _ in range(30):
            info = _random_step(F, size, k, rng)
            loc, dr, r = C.marginal_bounds(info, F)
            phi = C.compute_credits(mode, r, info, F, k, rng=rng)
            assert C.efficiency_error(phi, r) < 1e-8, name
            assert np.all(phi >= dr - 1e-9), name
            assert np.all(phi <= loc + 1e-9), name


def test_fix_is_index_order_marginal():
    rng = np.random.default_rng(3)
    for name, F, size in _objectives():
        for _ in range(20):
            info = _random_step(F, size, 3, rng)
            loc, dr, r = C.marginal_bounds(info, F)
            phi = C.compute_credits("FIX", r, info, F, 3)
            # first agent arrives first, last agent arrives last
            assert phi[0] == pytest.approx(loc[0], abs=1e-9), name
            assert phi[-1] == pytest.approx(dr[-1], abs=1e-9), name
            # an explicit order reproduces the same marginals permuted
            rev = C.fixed_order_credit(info, F, order=[2, 1, 0])
            assert rev[2] == pytest.approx(loc[2], abs=1e-9), name
            assert rev[0] == pytest.approx(dr[0], abs=1e-9), name


def test_mc1_is_unbiased_for_shapley():
    """Mean of MC1 over many draws -> exact Shapley (permutation backend)."""
    rng = np.random.default_rng(11)
    k = 3
    for name, F, size in _objectives():
        info = _random_step(F, size, k, rng)
        r = C.marginal_bounds(info, F)[2]
        if r <= 0:
            continue
        exact = shapley.compute(info["S_prev"], info["patches"], F,
                                backend="permutation")
        draws = np.stack([C.compute_credits("MC1", r, info, F, k, rng=rng)
                          for _ in range(6000)])
        # each draw is one of 3! = 6 orderings; 6000 draws keep the mean
        # within a few percent of r
        assert np.allclose(draws.mean(0), exact, atol=0.05 * r + 1e-9), name


def test_mc1_needs_rng_and_is_reproducible():
    rng = np.random.default_rng(0)
    name, F, size = next(_objectives())
    info = _random_step(F, size, 4, rng)
    r = C.marginal_bounds(info, F)[2]
    with pytest.raises(ValueError, match="rng"):
        C.compute_credits("MC1", r, info, F, 4)
    a = [C.compute_credits("MC1", r, info, F, 4,
                           rng=np.random.default_rng(5)) for _ in range(2)]
    assert np.array_equal(a[0], a[1])


def test_equal_split_is_efficient_and_pays_null_agents():
    rng = np.random.default_rng(1)
    name, F, size = next(_objectives())
    info = _random_step(F, size, 3, rng)
    # agent 2 stands inside S: a null agent
    info["patches"][2] = info["S_prev"] & False
    info["patches"][2].flat[np.flatnonzero(info["S_prev"])[0]] = True
    loc, dr, r = C.marginal_bounds(info, F)
    assert loc[2] == 0.0
    phi = C.compute_credits("EQ", r, info, F, 3)
    assert C.efficiency_error(phi, r) < 1e-12
    assert np.allclose(phi, r / 3)
    if r > 0:
        assert phi[2] > 0          # not admissible


def test_mode_lists():
    for m in C.ORDER_MODES:
        assert m in C.CREDIT_MODES and m in C.EFFICIENT_MODES
        assert m not in C.BRACKETED_MODES and m not in C.SHAPLEY_MODES
    from macs import config as CFG
    for m in C.ORDER_MODES:
        assert m in CFG.ISLAND_MODES
        assert m in CFG.DECOY_MODES
        assert m in CFG.CROWDED_MODES


def test_h4_batches_match_family(tmp_path):
    want = {"h4_crowded": ("crowded", 16, "final_crowded", [1, 2, 3, 4, 5, 6]),
            "h4_islands": ("islands", 6, "final_islands", [1, 2, 3, 4, 5, 6]),
            "h4_decoy": ("decoy", 6, "final_decoy", [1, 2, 3, 4, 5, 6]),
            "h4_islands_7_12": ("islands", 6, "final_islands",
                                [7, 8, 9, 10, 11, 12]),
            "h4_decoy_7_12": ("decoy", 6, "final_decoy",
                              [7, 8, 9, 10, 11, 12])}
    for name, (exp, k, sub, seeds) in want.items():
        jobs = RB.build_jobs([name], tmp_path)
        assert len(jobs) == 18, name
        assert {j["mode"] for j in jobs} == {"FIX", "MC1", "EQ"}
        assert {j["exp"] for j in jobs} == {exp}
        assert {j["k"] for j in jobs} == {k}
        assert sorted({j["seed"] for j in jobs}) == seeds
        assert all(j["lr"] == 2e-5 and j["time_obs"] for j in jobs)
        assert all(j["log_dir"].endswith(sub) for j in jobs)
        assert all(j["cfg"]["n_episodes"] == 8000 for j in jobs)
        assert len({j["label"] for j in jobs}) == 18
    # the MACS runs H4 pairs with use the same label scheme and folder
    macs = RB.build_jobs(["crowded_core"], tmp_path)
    h4 = RB.build_jobs(["h4_crowded"], tmp_path)
    m16 = {j["label"].replace("_MACS_", "_FIX_") for j in macs
           if j["k"] == 16 and j["mode"] == "MACS"}
    assert m16 == {j["label"] for j in h4 if j["mode"] == "FIX"}


@pytest.mark.parametrize("mode", ["FIX", "MC1", "EQ"])
def test_tiny_training_run_is_efficient(tmp_path, mode):
    pytest.importorskip("torch")
    from macs.train import train
    log = train(lambda: SaturatingCoverageEnv(size=12, horizon=8, k=3,
                                              patch=1, region=4,
                                              cap_frac=0.5),
                "Saturating 12x12", mode=mode, n_episodes=4, warmup=16,
                batch_size=8, eval_every=2, n_eval=1, log_every=2,
                target_every=2, log_dir=str(tmp_path), seed=1)
    errs = [x for x in log["per_block"]["credit_sum_err"] if x is not None]
    assert errs and max(errs) < 1e-6
    assert log["config"]["method"] == mode
