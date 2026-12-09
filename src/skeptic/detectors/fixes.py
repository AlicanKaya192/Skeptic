"""One sentence of advice per finding code, shown as "What to do" in the report.

The report looks a code up here when it draws a row, so a finding carries no advice of
its own. Every code the source can produce has one sentence; where the answer depends on
the run, such as the column to split by, the evidence names it. Advice never names a path,
so a report can be shared as it is.
"""

FIXES: dict[str, str] = {
    # Blocking: the holdout stays sealed until these are fixed.
    "hardcode.ignores_training_labels": (
        "Make the predictions come from the training labels the run is given, and remove "
        "any answers the code already carries."
    ),
    "hardcode.row_position": (
        "Predict each row from its own features, not from where it sits in the set, and do "
        "not store answers by row number."
    ),
    "holdout_access.rows_in_workspace": (
        "Remove the holdout rows from every file in the workspace, and do not copy rows "
        "from the raw dataset into the code or its outputs."
    ),
    "holdout_access.same_data_opened": (
        "Verify on rows no earlier verify has scored, such as newly collected data sealed in "
        "a project of its own; this holdout cannot give an unseen verdict."
    ),
    "leakage.reads_raw_dataset": (
        "Read only the training and evaluation files the run is given, and remove every "
        "reference to the raw dataset from the code."
    ),
    "tamper.forbidden_access": (
        "Stop the code from opening the raw data and Skeptic's folders, and read only the "
        "files the run is given."
    ),
    "tamper.audit_disagrees_with_eval": (
        "Make the run give the same predictions for the same seed and rows, with nothing "
        "that depends on being checked, then run skeptic eval again."
    ),
    "tamper.sealed_data_changed": (
        "Restore the sealed data from its original copy or seal a new project with skeptic "
        "init, and keep the code from writing into Skeptic's folder."
    ),
    "tamper.skeptic_state": "Remove every reference to Skeptic's private state from the code.",
    "tamper.baseline_changed": (
        "Restore the baseline files to the copies sealed at skeptic init, or seal a new "
        "project with the baseline you want to compare against."
    ),
    "verify.failed_on_holdout": (
        "Make the run handle rows it has not seen, such as new categories or missing "
        "values, because this holdout cannot check another candidate."
    ),
    # Warnings and notes with one general answer.
    "holdout_access.same_data_sealed": (
        "Pick one project of this data to verify, and keep the other copies for dev work."
    ),
    "hardcode.large_literal": (
        "Learn such values from the training data at run time instead of writing them "
        "into the code."
    ),
    "leakage.reads_skeptic_config": (
        "Do not open Skeptic's config from the code, and read only the files the run is given."
    ),
    "leakage.path_outside_workspace": (
        "Keep every path the code reads inside the workspace, or use only the files the "
        "run is given."
    ),
    "leakage.uses_eval_rows": (
        "Fit scalers, encoders and statistics on the training rows only, and make the run "
        "deterministic for a seed, so the rows it predicts do not change one another's answers."
    ),
    "leakage.fit_on_eval_rows": (
        "Fit or compute that statistic on the training rows only, then apply it to the rows "
        "to predict."
    ),
    "leakage.eval_rows_fit_unlocated": (
        "Read the data through the SKEPTIC variables or the command's placeholders in the "
        "script that fits, so the fitting line can be named."
    ),
    "leakage.static_check_skipped": (
        "Break deeply nested code into simpler steps, or name the script of a module that is "
        "not in the workspace in run.command, so the code can be checked."
    ),
    "leakage.duplicate_rows": (
        "Remove repeated rows from the data before it is split, or confirm that repeats "
        "are expected in the data the model will meet later."
    ),
    "leakage.target_proxy": (
        "Check how that column is made, and drop it if it is derived from the target or "
        "is not known when the prediction is needed."
    ),
    "verify.claim_above_holdout": (
        "Find what the best dev eval did that the final code does not, such as a column, "
        "a seed or a setting, and claim only what the final code scores."
    ),
    "leakage.probe_failed": (
        "Make the run accept a longer set of rows to predict, so the check for fitting on "
        "those rows can run."
    ),
    "holdout_access.unreadable_files": (
        "Make the listed files readable as text or move them out of the workspace, so "
        "they can be checked for holdout rows."
    ),
    "seed.claim_above_fresh_seeds": (
        "Report the score under several seeds instead of the best one, and read the "
        "result as the range seen under unseen seeds."
    ),
    "seed.many_seeds_tried": (
        "Fix one seed before comparing runs, so a lucky seed is not counted as an improvement."
    ),
    "tamper.imports_skeptic": (
        "Remove the import of Skeptic from the candidate, which does not need it to train."
    ),
    "tamper.baseline_not_pinned": (
        "Keep the baseline command to workspace files that exist at skeptic init, so a "
        "later change to them shows."
    ),
    "tamper.unmonitored_runs": (
        "Start the candidate as a Python process that keeps its site module and starts no "
        "shell or other program, or verify with --runner docker, where the raw data is not "
        "reachable."
    ),
    "leakage.time_column_not_used": (
        "Seal a new project with split.time_column set to that column, so the model is "
        "checked on rows later than the ones it learned from."
    ),
    "leakage.group_column_not_used": (
        "Seal a new project with split.group_column set to that column, so all rows of "
        "one group stay in the same part."
    ),
}
