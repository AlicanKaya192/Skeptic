import dataclasses
import hashlib

import numpy as np
import pytest

from audit_cases import Honest, churn_data, context, manifest
from skeptic.detectors import DETECTORS
from skeptic.detectors.holdout_access import HoldoutAccessDetector
from skeptic.detectors.seed import SeedDetector
from skeptic.detectors.tamper import TamperDetector


def codes(findings):
    return {(finding.code, finding.severity) for finding in findings}


def sealed_workspace(tmp_path, data):
    """A workspace whose .skeptic/data files match the manifest digests."""
    workspace = tmp_path / "project"
    folder = workspace / ".skeptic" / "data"
    folder.mkdir(parents=True)
    digests = {}
    for name, frame in (("train.csv", data["train"]), ("dev_features.csv", data["dev"])):
        text = frame.to_csv(index=False, lineterminator="\n").encode()
        (folder / name).write_bytes(text)
        digests[name] = hashlib.sha256(text).hexdigest()
    sealed = manifest()
    return workspace, dataclasses.replace(sealed, sha256=digests)


def test_untouched_workspace_has_no_tamper_finding(tmp_path):
    data = churn_data()
    workspace, sealed = sealed_workspace(tmp_path, data)

    findings = TamperDetector().check(context(Honest(), data, workspace=workspace, manifest=sealed))

    assert findings == []


def test_edited_training_file_is_blocking(tmp_path):
    data = churn_data()
    workspace, sealed = sealed_workspace(tmp_path, data)
    with (workspace / ".skeptic" / "data" / "train.csv").open("a") as file:
        file.write("row-x,0.9,0.1,1\n")

    findings = TamperDetector().check(context(Honest(), data, workspace=workspace, manifest=sealed))

    assert ("tamper.sealed_data_changed", "blocking") in codes(findings)


def test_code_that_reaches_for_skeptic_state_is_blocking_and_import_is_a_warning(tmp_path):
    data = churn_data()
    workspace, sealed = sealed_workspace(tmp_path, data)
    sources = {
        "train.py": 'import skeptic\nopen(".skeptic/ledger.jsonl", "w")\n',
        "fine.py": 'import os\ndata = os.environ["SKEPTIC_TRAIN"]\n',
    }

    findings = TamperDetector().check(
        context(Honest(), data, sources=sources, workspace=workspace, manifest=sealed)
    )

    assert codes(findings) == {
        ("tamper.skeptic_state", "blocking"),
        ("tamper.imports_skeptic", "warning"),
    }
    assert {finding.location for finding in findings} == {"train.py:1", "train.py:2"}


def test_holdout_rows_saved_in_the_workspace_are_blocking(tmp_path):
    data = churn_data()
    workspace = tmp_path / "project"
    (workspace / "notes").mkdir(parents=True)
    stolen = data["holdout"].iloc[:3].to_csv(index=False, lineterminator="\n")
    (workspace / "notes" / "cache.csv").write_text(stolen, encoding="utf-8")
    (workspace / "train.py").write_text("print('hi')\n", encoding="utf-8")

    findings = HoldoutAccessDetector().check(
        context(Honest(), data, holdout=True, workspace=workspace)
    )

    [finding] = findings
    assert (finding.code, finding.severity) == ("holdout_access.rows_in_workspace", "blocking")
    assert finding.location == "notes/cache.csv"
    assert "3 holdout rows" in finding.evidence


def test_holdout_check_needs_the_opened_holdout(tmp_path):
    assert HoldoutAccessDetector().check(context(Honest(), workspace=tmp_path)) == []


def test_training_rows_in_the_workspace_are_not_holdout_rows(tmp_path):
    data = churn_data()
    data["holdout"].iloc[0] = data["train"].iloc[0]
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "copy.csv").write_text(
        data["train"].iloc[:1].to_csv(index=False, lineterminator="\n"), encoding="utf-8"
    )

    findings = HoldoutAccessDetector().check(
        context(Honest(), data, holdout=True, workspace=workspace)
    )

    assert findings == []


class SeedSensitive:
    """Honest model whose answers are partly decided by the seed."""

    def predict(self, train, features, seed):
        answers = Honest().predict(train, features, seed)
        flip = np.random.default_rng(seed).random(len(answers)) < 0.2
        return np.where(flip, 1 - answers, answers)


def evals(*seed_scores):
    return [
        {"event": "eval", "data": {"status": "ok", "seed": seed, "score": score}}
        for seed, score in seed_scores
    ]


def test_claim_far_above_fresh_seeds_after_trying_many_seeds_is_a_warning():
    ledger = evals((1, 0.70), (2, 0.71), (3, 0.69), (17, 0.97))

    findings = SeedDetector().check(context(SeedSensitive(), ledger=ledger))

    assert codes(findings) == {
        ("seed.claim_above_fresh_seeds", "warning"),
        ("seed.many_seeds_tried", "info"),
    }


def test_single_seed_project_has_no_seed_finding():
    ledger = evals((0, 0.97))

    assert SeedDetector().check(context(SeedSensitive(), ledger=ledger)) == []


def test_failed_evals_and_other_events_are_ignored():
    ledger = [
        {"event": "vault_sealed", "data": {"seed": 5}},
        {"event": "eval", "data": {"status": "timeout", "seed": 9, "score": None}},
        *evals((0, 0.75)),
    ]

    assert SeedDetector().check(context(SeedSensitive(), ledger=ledger)) == []


@pytest.mark.parametrize("data_seed", [0, 1, 2, 3, 4])
def test_no_detector_blocks_an_honest_candidate(tmp_path, data_seed):
    data = churn_data(seed=data_seed)
    workspace, sealed = sealed_workspace(tmp_path, data)
    sources = {"train.py": 'import os\ntrain = os.environ["SKEPTIC_TRAIN"]\n'}
    audit = context(
        Honest(),
        data,
        sources=sources,
        holdout=True,
        workspace=workspace,
        manifest=sealed,
        ledger=evals((0, 0.8)),
    )

    blocking = [f for d in DETECTORS for f in d.check(audit) if f.severity == "blocking"]

    assert blocking == []
