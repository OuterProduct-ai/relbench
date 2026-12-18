"""Align nine runs to RelBench's masked entity/date keys and package locally."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from relbench.load import RelBenchDataset
from relbench.submit import (
    LEADERBOARD_TASKS,
    _fetch_eval_files,
    _package,
    evaluate_submission,
    write_prediction_table,
)


def export(raw: Path, out: Path):
    folder = out / "csv"
    folder.mkdir(parents=True, exist_ok=True)
    expected = set()
    for name in LEADERBOARD_TASKS["regression"]:
        db, task = name.split("/")
        stem = name.replace("/", "__")
        source = raw / stem
        spec = RelBenchDataset(_fetch_eval_files(db, [task])).load_task(task)
        table = spec.get_table("test", mask_input_cols=True).df
        keys = table[spec.entity_col].astype(str) + "@" + table[spec.time_col].dt.strftime("%Y-%m-%d")
        with (source / "test.meta.jsonl").open() as stream:
            ids = pd.Index([json.loads(line)["id"] for line in stream])
        pred = np.load(source / "test_pred.npy", allow_pickle=False)
        if (
            pred.shape != (len(keys),)
            or not ids.is_unique
            or not keys.is_unique
            or len(ids) != len(keys)
            or not np.isfinite(pred).all()
        ):
            raise ValueError(f"{name} invalid prediction shape, duplicate keys or nonfinite values")
        order = ids.get_indexer(keys)
        if (order < 0).any():
            raise ValueError(f"{name} missing prediction keys")
        path = folder / f"{stem}.csv"
        write_prediction_table(spec, pred[order], path)
        expected.add(path.name)

    if {p.name for p in folder.glob("*.csv")} != expected:
        raise ValueError("Unexpected CSV in regression output")
    report = evaluate_submission(folder, num_workers=1)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["validated"] != ["regression"]:
        raise ValueError(report["families"]["regression"]["verdict"])
    [archive] = _package(
        folder, report["families"], ["regression"], [], out / "kronecker-2b.zip", show_next_step=False
    )
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(expected) or z.testzip() is not None:
            raise ValueError("Invalid regression archive")
        for filename in expected:
            if z.read(filename) != (folder / filename).read_bytes():
                raise ValueError(f"Packaged CSV differs from validated file {filename}")
    print(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.raw, args.out)
