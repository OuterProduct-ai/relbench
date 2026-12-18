"""Blend a sweep's seeds into one submission entry: the equal-weight mean of their test logits.

    python blend.py merge <task> <name> <driver run> ...
    python blend.py loss  <task> <name> <driver run> ...

`merge` takes every seed's final checkpoint, from the driver Runs that each trained some of the config's seeds
(results/<name>/<driver run>/), scores their blend on RelBench's test table, writes ensemble-<name>-test.jsonl and
ensemble-<name>.json to out/<name>/seeds-merged/, and uploads them to results/<name>/seeds-merged/ on
relbench-cluster-sweeps, where export_submission.py finds them. `loss` prints the step with the lowest seed-mean
validation loss (NLL) among those every seed reached: a train-only run's refit length. Needs OUTERPRODUCT_API_KEY.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from pathlib import Path

VOLUME = "relbench-cluster-sweeps"
OUT = Path(__file__).resolve().parent / "out"


async def read(vol, key):
    return bytes(await (await vol.get.aio(key)).bytes_async())


async def summaries(vol, sweep, runs):
    """Each seed's summary.json in the driver Runs' results: {seed: (driver run, summary)}."""
    found = {}
    for run in runs:
        base = f"results/{sweep}/{run}/cluster/"
        keys = [item["path"] async for batch in vol.list(base) for item in batch if item["path"].endswith("/summary.json")]
        for key in keys:
            if key[len(base) :].count("/") != 1:
                continue
            summary = json.loads(await read(vol, key))
            if summary["run"] in found:
                sys.exit(f"{summary['run']} was trained by {found[summary['run']][0]} and {run}")
            found[summary["run"]] = (run, summary)
    if not found:
        sys.exit(f"no seed summaries under results/{sweep}/ for {', '.join(runs)}")
    return found


async def merge(vol, sweep, runs):
    chosen = {}
    for seed, (run, summary) in (await summaries(vol, sweep, runs)).items():
        step = summary["last_step"]
        if summary["updates"] != step:
            sys.exit(f"{seed}: its last checkpoint is step {step}, not its {summary['updates']} updates")
        chosen[seed] = dict(driver=run, step=step)
    return "equal-weight logit mean of every seed's final checkpoint", chosen


async def loss(vol, sweep, runs):
    curves = {seed: {int(step): s for step, s in summary["val_scores"].items()} for seed, (_, summary) in (await summaries(vol, sweep, runs)).items()}
    common = set.intersection(*(set(curve) for curve in curves.values()))
    mean = {step: sum(curve[step]["nll"] for curve in curves.values()) / len(curves) for step in common}
    step = min(mean, key=lambda s: (mean[s], s))
    print(f"seed-mean validation NLL is lowest at step {step} ({mean[step]:.5f}) of {len(common)} checkpoints every seed reached")


def blend(task, predictions, folder):
    """The equal-weight logit mean of the seeds' P(yes) for every test row, and its test AUROC."""
    import numpy as np
    from relbench.load import RelBenchDataset
    from relbench.submit import _fetch_eval_files, evaluate_task, write_prediction_table

    logits = {}
    for rows in predictions.values():
        for row in rows:
            p = min(max(row["probabilities"][0], 1e-12), 1 - 1e-12)  # option 0 is "yes"
            logits.setdefault(row["id"], []).append(math.log(p / (1 - p)))
    if any(len(v) != len(predictions) for v in logits.values()):
        sys.exit("the seeds disagree on the test ids")
    probs = {i: 1 / (1 + math.exp(-sum(v) / len(v))) for i, v in logits.items()}
    db, name = task.split("/")
    relbench_task = RelBenchDataset(_fetch_eval_files(db, [name])).load_task(name)
    test = relbench_task.get_table("test", mask_input_cols=True).df
    ids = test[relbench_task.entity_col].astype(str) + "@" + test[relbench_task.time_col].dt.strftime("%Y-%m-%d")
    if set(ids) != set(probs):
        sys.exit(f"{len(set(ids) - set(probs))} test rows unpredicted, {len(set(probs) - set(ids))} not in the test table")
    csv = folder / "blend.csv"
    write_prediction_table(relbench_task, np.array([probs[i] for i in ids]), csv)
    return probs, evaluate_task(task, csv)["roc_auc"]


async def run(args):
    import outerproduct as op

    client = op.OuterProductClient(
        api_key=os.environ["OUTERPRODUCT_API_KEY"],
        base_url=os.environ.get("OUTERPRODUCT_BASE_URL", "https://api.outerproduct.com"),
    )
    vol = client.volumes.from_name(VOLUME)
    if args.rule == "loss":
        return await loss(vol, args.sweep, args.runs)
    rule, chosen = await merge(vol, args.sweep, args.runs)
    dest = args.sweep
    folder = OUT / dest / "seeds-merged"
    folder.mkdir(parents=True, exist_ok=True)
    predictions = {}
    for seed, c in chosen.items():
        data = await read(vol, f"results/{args.sweep}/{c['driver']}/cluster/{seed}/predictions/test-step-{c['step']}.jsonl")
        predictions[seed] = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    probs, auc = blend(args.task, predictions, folder)
    names = (f"ensemble-{dest}-test.jsonl", f"ensemble-{dest}.json")
    with (folder / names[0]).open("w") as stream:
        for i, p in probs.items():
            stream.write(json.dumps({"id": i, "equal/logit": [p, 1 - p]}) + "\n")
    summary = {"rule": rule, "seeds": chosen, "equal": {"logit": {"test": auc}}}
    (folder / names[1]).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(chosen, indent=1))
    print(f"{len(chosen)} seeds, test AUROC {auc:.5f} over {len(probs)} rows; wrote {folder}/")
    if not args.no_upload:
        for name in names:
            await vol.put.aio(f"results/{dest}/seeds-merged/{name}", (folder / name).read_bytes())
            print(f"uploaded results/{dest}/seeds-merged/{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rule", choices=("merge", "loss"))
    parser.add_argument("task", help="<database>/<task>, e.g. rel-avito/user-clicks")
    parser.add_argument("sweep", help="The config's name: its results are under results/<name>/")
    parser.add_argument("runs", nargs="+", help="The driver Runs that trained the config's seeds")
    parser.add_argument("--no-upload", action="store_true", help="Write out/<dest>/seeds-merged/ only")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
