"""Drug-effect statistics: the package must reproduce the committed results table exactly."""

import json

import numpy as np
import pandas as pd
import pytest

from cardiomotion.stats import bland_altman, bootstrap_ci, drug_effects, experiment_of, icc_a1, verdict


def test_experiment_is_parsed_from_archive_names():
    assert experiment_of("Quartz.2862.D1.Myk.300nM.GFP.m019.7z") == "Quartz.2862.D1.Myk"
    assert experiment_of("Quartz.2862.D1.Myk.baseline.GFP.m001.7z") == "Quartz.2862.D1.Myk"
    assert experiment_of("Quartz.2862.D2.ET1.10min.m018.7z") == "Quartz.2862.D2.ET1"
    assert experiment_of("Quartz.Obj.Test.H2O.long.Iso.50nM.GFP.m001.7z") == "Quartz.Obj.Test.H2O.long"
    assert experiment_of("Quartz.Obj.Test.H2O.long.baseline.m020.7z") == "Quartz.Obj.Test.H2O.long"


def test_verdict_rules():
    assert verdict({"ci_low": 0.1, "ci_high": 0.3}, "up") == "confirmed"
    assert verdict({"ci_low": -0.3, "ci_high": -0.1}, "up") == "contradicted"
    assert verdict({"ci_low": -0.1, "ci_high": 0.2}, "up") == "not detected"
    assert verdict({"ci_low": -0.3, "ci_high": -0.1}, None) == "exploratory"
    assert verdict({"ci_low": np.nan, "ci_high": np.nan}, "down") == "insufficient data"


def test_bootstrap_ci_brackets_the_mean():
    est, lo, hi = bootstrap_ci(np.random.default_rng(0).normal(1.0, 0.2, 40))
    assert lo < est < hi and lo < 1.0 < hi


def test_agreement_statistics_on_identical_and_shifted_data():
    a = np.linspace(1, 10, 20)
    assert icc_a1(a, a) == pytest.approx(1.0)
    ba = bland_altman(a + 0.5, a)
    assert ba["bias"] == pytest.approx(0.5) and ba["loa_low"] == pytest.approx(0.5)


def test_drug_effects_reproduce_the_committed_table(results_dir):
    prereg = json.load(open(results_dir / "prereg" / "preregistration.json", encoding="utf-8"))
    got = drug_effects(pd.read_csv(results_dir / "drug_movies.csv"), prereg["expectations"])
    want = pd.read_csv(results_dir / "drug_effects.csv")
    assert list(got.columns) == list(want.columns)
    assert (got[["drug", "role", "metric", "verdict"]].values == want[["drug", "role", "metric", "verdict"]].values).all()
    for c in ["n_pairs", "log_ratio", "ci_low", "ci_high", "fold_change"]:
        np.testing.assert_allclose(got[c].to_numpy(float), want[c].to_numpy(float), rtol=1e-9)


def test_headline_results(results_dir):
    eff = pd.read_csv(results_dir / "drug_effects.csv").set_index(["drug", "metric"])
    assert eff.loc[("mavacamten", "amplitude"), "verdict"] == "confirmed"
    assert eff.loc[("mavacamten", "amplitude"), "n_pairs"] == 20
    assert eff.loc[("isoproterenol", "beat_rate_bpm"), "verdict"] == "not detected"
