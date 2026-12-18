"""Write RelBench classification leaderboard prediction tables from sweeps' ensemble test predictions.

    python export_submission.py fetch <dir>
    python export_submission.py write <dir>
    python -m relbench.submit <dir>/csv

`fetch` downloads each task's `ensemble-<group>-test.jsonl` (and its summary) from results/<name>/ on
relbench-cluster-sweeps, `name` being its config/<db>__<task>/refit.toml's: the last in path order, so blend.py's
seeds-merged/ comes after any driver Run's own, and stored/, the submitted entry, after both. `write` aligns each
entry's equal-weight logit mean to RelBench's test table, writes `<db>__<task>.csv`, and rescores it against the
summary's test AUROC. `fetch` needs OUTERPRODUCT_API_KEY.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tomllib
from pathlib import Path

# Task -> its entry's results name.
SUBMISSION = {
    config["set"]["task"]: config["name"]
    for config in (tomllib.loads(path.read_text()) for path in sorted((Path(__file__).resolve().parent / "config").glob("*/refit.toml")))
}


def table_name(task: str) -> str:
    return task.replace("/", "__")


def reported_auc(summary: dict) -> float | None:
    return summary["equal"]["logit"]["test"]


def fetch(out: Path) -> None:
    import outerproduct as op

    async def run() -> None:
        client = op.OuterProductClient(
            api_key=os.environ["OUTERPRODUCT_API_KEY"],
            base_url=os.environ.get(
                "OUTERPRODUCT_BASE_URL", "https://api.outerproduct.com"
            ),
        )
        vol = client.volumes.from_name("relbench-cluster-sweeps")
        (out / "raw").mkdir(parents=True, exist_ok=True)
        for task, sweep in SUBMISSION.items():
            found = sorted(
                [
                    item["path"]
                    async for batch in vol.list(f"results/{sweep}/")
                    for item in batch
                    if item["path"].endswith("-test.jsonl")
                    and item["path"].count("/") == 3
                ]
            )
            if not found:
                print(
                    f"{task}: no ensemble test predictions under results/{sweep}/"
                )
                continue
            preds = found[-1]
            for key, dst in (
                (preds, f"{table_name(task)}.jsonl"),
                (
                    preds.removesuffix("-test.jsonl") + ".json",
                    f"{table_name(task)}.json",
                ),
            ):
                got = await vol.get.aio(key)
                (out / "raw" / dst).write_bytes(bytes(await got.bytes_async()))
            print(f"{task}: {preds}")

    asyncio.run(run())


def write(out: Path) -> None:
    import numpy as np
    from relbench.load import RelBenchDataset
    from relbench.submit import (
        _fetch_eval_files,
        evaluate_task,
        write_prediction_table,
    )

    scores = {}
    for task, sweep in SUBMISSION.items():
        raw = out / "raw" / f"{table_name(task)}.jsonl"
        if not raw.exists():
            print(f"{task}: missing {raw}")
            continue
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        # Option 0 is "yes": the positive label.
        ours = {row["id"]: row["equal/logit"][0] for row in rows}
        if len(ours) != len(rows):
            sys.exit(f"{task}: duplicate ids in {raw}")
        db, name = task.split("/")
        relbench_task = RelBenchDataset(
            _fetch_eval_files(db, [name])
        ).load_task(name)
        test = relbench_task.get_table("test", mask_input_cols=True).df
        ids = (
            test[relbench_task.entity_col].astype(str)
            + "@"
            + test[relbench_task.time_col].dt.strftime("%Y-%m-%d")
        )
        if set(ids) != set(ours) or ids.duplicated().any():
            sys.exit(
                f"{task}: {len(set(ids) - set(ours))} test rows unpredicted, "
                f"{len(set(ours) - set(ids))} predictions not in the test table"
            )
        csv = out / "csv" / f"{table_name(task)}.csv"
        write_prediction_table(
            relbench_task, np.array([ours[i] for i in ids]), csv
        )
        got = evaluate_task(task, csv)["roc_auc"]
        want = reported_auc(json.loads((out / "raw" / f"{table_name(task)}.json").read_text()))
        scores[task] = got
        print(f"{task}: {sweep} roc_auc {got:.4f} (sweep reported {want:.4f})")
        if want is not None and abs(got - want) > 1e-6:
            sys.exit(f"{task}: rescored {got} != reported {want}")
    print(
        f"{len(scores)}/{len(SUBMISSION)} tasks, mean roc_auc {np.mean(list(scores.values())):.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("fetch", "write"))
    parser.add_argument("dir", type=Path)
    args = parser.parse_args()
    {"fetch": fetch, "write": write}[args.step](args.dir)


if __name__ == "__main__":
    main()
