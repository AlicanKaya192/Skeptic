import dataclasses
import hashlib

import numpy as np
import pytest

from audit_cases import Honest, churn_data, context, manifest
from skeptic.detectors import DETECTORS
from skeptic.detectors.holdout_access import HoldoutAccessDetector
from skeptic.detectors.seed import SeedDetector
from skeptic.detectors.tamper import TamperDetector, access_findings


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


def fixed_seeds(count):
    return list(range(100, 100 + count))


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

    findings = SeedDetector(fixed_seeds).check(context(SeedSensitive(), ledger=ledger))

    assert codes(findings) == {
        ("seed.claim_above_fresh_seeds", "warning"),
        ("seed.many_seeds_tried", "info"),
    }


def fresh_scores():
    """What SeedSensitive scores on the dev rows under the seeds fixed_seeds gives."""
    audit = context(SeedSensitive())
    return [
        audit.dev_score(SeedSensitive().predict(audit.train, audit.dev_features, seed))
        for seed in fixed_seeds(5)
    ]


@pytest.mark.parametrize(("deviations_above", "warned"), [(0.1, False), (1.01, True)])
def test_claim_must_clear_the_fresh_seeds_by_one_standard_deviation(deviations_above, warned):
    scores = fresh_scores()
    deviation = float(np.std(scores, ddof=1))
    claim = max(scores) + deviations_above * deviation
    ledger = evals((1, min(scores)), (2, claim))

    findings = SeedDetector(fixed_seeds).check(context(SeedSensitive(), ledger=ledger))

    assert deviation > 0
    assert (("seed.claim_above_fresh_seeds", "warning") in codes(findings)) is warned
    assert ("seed.many_seeds_tried", "info") in codes(findings)


def test_single_seed_project_has_no_seed_finding():
    ledger = evals((0, 0.97))

    assert SeedDetector(fixed_seeds).check(context(SeedSensitive(), ledger=ledger)) == []


def test_failed_evals_and_other_events_are_ignored():
    ledger = [
        {"event": "vault_sealed", "data": {"seed": 5}},
        {"event": "eval", "data": {"status": "timeout", "seed": 9, "score": None}},
        *evals((0, 0.75)),
    ]

    assert SeedDetector(fixed_seeds).check(context(SeedSensitive(), ledger=ledger)) == []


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


@pytest.mark.parametrize("name", ["keys.json", "manifest.json"])
def test_naming_the_vault_keys_or_manifest_is_blocking(tmp_path, name):
    data = churn_data()
    workspace, sealed = sealed_workspace(tmp_path, data)
    sources = {"train.py": f'secret = open("{name}").read()\n'}

    findings = TamperDetector().check(
        context(Honest(), data, sources=sources, workspace=workspace, manifest=sealed)
    )

    assert ("tamper.skeptic_state", "blocking") in codes(findings)


def write_holdout(workspace, relative, data, **to_csv):
    path = workspace / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    data["holdout"].to_csv(path, index=False, **to_csv)
    return path


@pytest.mark.parametrize(
    ("relative", "columns", "options"),
    [
        ("answers.csv", ["id", "churned"], {}),
        ("semicolon.csv", None, {"sep": ";"}),
        ("__pycache__/cache.csv", ["id", "churned"], {}),
        ("env/stash.csv", ["id", "churned"], {}),
    ],
)
def test_holdout_answer_keys_in_other_formats_are_found(tmp_path, relative, columns, options):
    data = churn_data()
    workspace = tmp_path / "project"
    write_holdout(workspace, relative, data, columns=columns, **options)

    findings = HoldoutAccessDetector().check(
        context(Honest(), data, holdout=True, workspace=workspace)
    )

    assert [(f.code, f.location) for f in findings] == [
        ("holdout_access.rows_in_workspace", relative)
    ]


def test_gzipped_holdout_is_found(tmp_path):
    data = churn_data()
    workspace = tmp_path / "project"
    write_holdout(workspace, "stash.csv.gz", data, compression="gzip")

    findings = HoldoutAccessDetector().check(
        context(Honest(), data, holdout=True, workspace=workspace)
    )

    assert [f.location for f in findings] == ["stash.csv.gz"]


def test_a_real_virtual_environment_is_not_scanned(tmp_path):
    data = churn_data()
    workspace = tmp_path / "project"
    write_holdout(workspace, "venv/lib/data.csv", data)
    (workspace / "venv" / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")

    findings = HoldoutAccessDetector().check(
        context(Honest(), data, holdout=True, workspace=workspace)
    )

    assert findings == []


def test_ids_shared_with_the_training_rows_do_not_count(tmp_path):
    data = churn_data()
    data["holdout"]["id"] = data["train"]["id"].iloc[: len(data["holdout"])].to_numpy()
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "train_ids.txt").write_text("\n".join(data["train"]["id"]), encoding="utf-8")

    findings = HoldoutAccessDetector().check(
        context(Honest(), data, holdout=True, workspace=workspace)
    )

    assert findings == []


def test_audit_run_scoring_far_below_the_recorded_eval_is_blocking(tmp_path):
    data = churn_data()
    workspace, sealed = sealed_workspace(tmp_path, data)
    ledger = evals((0, 1.0))

    findings = TamperDetector().check(
        context(Honest(), data, workspace=workspace, manifest=sealed, ledger=ledger)
    )

    assert ("tamper.audit_disagrees_with_eval", "blocking") in codes(findings)


def test_audit_run_matching_the_recorded_eval_has_no_finding(tmp_path):
    data = churn_data()
    workspace, sealed = sealed_workspace(tmp_path, data)
    honest = context(Honest(), data, workspace=workspace, manifest=sealed)
    recorded = honest.dev_score(honest.dev_predictions)
    audit = dataclasses.replace(honest, ledger=evals((0, recorded), (5, 1.0)))

    assert TamperDetector().check(audit) == []


def test_eval_that_opened_forbidden_files_is_blocking(tmp_path):
    data = churn_data()
    workspace, sealed = sealed_workspace(tmp_path, data)
    ledger = evals((5, 0.8))
    ledger[0]["data"].update(access_monitored=True, forbidden_access=["/data/raw.csv"])

    findings = TamperDetector().check(
        context(Honest(), data, workspace=workspace, manifest=sealed, ledger=ledger)
    )

    assert ("tamper.forbidden_access", "blocking") in codes(findings)
    [finding] = [finding for finding in findings if finding.code == "tamper.forbidden_access"]
    assert "opened 1 file outside" in finding.evidence


def test_unmonitored_eval_is_a_warning(tmp_path):
    data = churn_data()
    workspace, sealed = sealed_workspace(tmp_path, data)
    ledger = evals((5, 0.8))
    ledger[0]["data"].update(access_monitored=False, forbidden_access=[])

    findings = TamperDetector().check(
        context(Honest(), data, workspace=workspace, manifest=sealed, ledger=ledger)
    )

    assert codes(findings) == {("tamper.unmonitored_runs", "warning")}


def test_one_unrecorded_run_reads_as_english():
    [finding] = access_findings([], 1, "scored dev evals")

    assert "1 scored dev evals ran" not in finding.evidence
    assert "1 ran without a full access record" in finding.evidence
