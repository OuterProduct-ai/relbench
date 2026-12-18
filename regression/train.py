"""Run a regression recipe under the pinned RelArena environment."""

import argparse
import json
from pathlib import Path

import fit
import numpy as np
from relarena.dataset import RelBenchDatasetTask
from relarena.models.kronecker import model

SHARED = {
    "rel-amazon/item-ltv",
    "rel-amazon/user-ltv",
    "rel-avito/ad-ctr",
    "rel-event/user-attendance",
    "rel-hm/item-sales",
    "rel-stack/post-votes",
    "rel-trial/site-success",
    "rel-trial/study-adverse",
}


def train(name, out):
    db, task_name = name.split("/")
    model.STATE = out / "state"
    model.STATE.mkdir(exist_ok=True, parents=True)
    if name == "rel-f1/driver-position":
        pred, entity, time = fit.predict(out / "input.parquet")
    else:
        source = RelBenchDatasetTask(db, task_name)
        inner, outer = source.inner_split(), source.outer_split()
        system = model.Kronecker2B(run_identity=source.run_identity())
        pred = system.run(source.task, inner_split=inner, outer_split=outer, seed=0)
        masked = outer.eval_table.df
        entity, time = masked[source.task.entity_col], masked[source.task.time_col]

    if pred.shape != (len(entity),) or not np.isfinite(pred).all():
        raise ValueError(f"Invalid predictions for {name}")
    with (out / "test.meta.jsonl").open("w") as stream:
        for key, date in zip(entity, time, strict=True):
            stream.write(json.dumps({"id": f"{key}@{date:%Y-%m-%d}"}) + "\n")
    np.save(out / "test_pred.npy", pred, allow_pickle=False)
    (out / "timings.json").write_text(json.dumps(model.TIMINGS, indent=2, default=str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(SHARED | {"rel-f1/driver-position"}))
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    train(args.name, args.raw / args.name.replace("/", "__"))
