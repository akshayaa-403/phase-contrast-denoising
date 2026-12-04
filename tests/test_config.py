"""The analysis settings must be exactly the ones frozen before the drug movies were analysed."""

import json

from cardiomotion.config import ANALYSIS, FROZEN_SHA256, config_hash


def test_settings_match_frozen_fingerprint():
    assert config_hash(ANALYSIS) == FROZEN_SHA256


def test_settings_match_preregistration_file(results_dir):
    prereg = json.load(open(results_dir / "prereg" / "preregistration.json", encoding="utf-8"))
    assert prereg["analysis_config_sha256"] == FROZEN_SHA256
    assert prereg["analysis_config"] == ANALYSIS


def test_freeze_came_before_drug_downloads(results_dir):
    """Every drug archive in the download log was fetched after the freeze timestamp."""
    prereg = json.load(open(results_dir / "prereg" / "preregistration.json", encoding="utf-8"))
    frozen = prereg["created_utc"][:19]
    drug_files = {f for c in ["isoproterenol", "mavacamten", "endothelin-1"] for f in prereg["movies"][c]}
    log = [json.loads(line) for line in open(results_dir / "prereg" / "download_log.jsonl", encoding="utf-8")]
    drug_rows = [r for r in log if r["file"] in drug_files]
    assert drug_rows, "no drug downloads logged"
    assert all(r["utc"][:19] > frozen for r in drug_rows)
