"""Fit Kronecker to F1 residuals and select the checkpoint and decoder by validation MAE."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from relarena.models.kronecker import model as k
from relarena.models.kronecker import prep

QUESTION = "Predict the driver's mean finishing position in the next 60 days minus the estimate."


def positions(rows, probabilities, knots, decoder):
    if decoder == "mean":
        residual = probabilities @ knots
    else:
        residual = knots[(probabilities.cumsum(axis=1) >= 0.5).argmax(axis=1)]
    return np.maximum(1, rows.offset.to_numpy() + residual)


def data_split(frame, name):
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        source = folder / "input.jsonl"
        with source.open("w") as out:
            for row in frame.itertuples(index=False):
                record = {
                    "id": f"{row.entity}@{row.cutoff:%Y-%m-%d}",
                    "prompt": row.prompt,
                    "criterion": QUESTION,
                    "options": [],
                    "option_ids": [],
                    "answer": 0,
                }
                if row.split != "test":
                    record["value"] = row.value
                out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        prep._pretokenize_file(
            source, folder, name, k.MODEL, k.REVISION, int(os.environ.get("RELARENA_CPUS", "8"))
        )
        split = k.Split(folder, name)
    return split


def predict(path):
    data = pd.read_parquet(path)
    val = data[data.split == "val"].reset_index(drop=True)
    test = data[data.split == "test"].reset_index(drop=True)
    inner = data[(data.split == "train") & (data.end < val.cutoff.min())]
    outer = data[(data.split != "test") & (data.end < test.cutoff.min())]
    assert not test.target.notna().any()
    assert inner.end.max() < val.cutoff.min() and outer.end.max() < test.cutoff.min()
    seeds = [42, 43]
    cfg = {"batch": 32, "rate": 6e-5, "head_rate": 3e-4}
    k.TIMINGS.update(
        plan=cfg,
        seeds=seeds,
        inner_rows=len(inner),
        val_rows=len(val),
        train_rows=len(outer),
        test_rows=len(test),
    )
    k.log(f"driver-position inner {len(inner)} val {len(val)} outer {len(outer)} test {len(test)}")
    train = data_split(inner, "inner")
    valid = data_split(val, "validation")
    per_epoch = -(-len(train.values) // cfg["batch"])
    total = 6 * per_epoch
    every = max(1, round(total / 8))
    decoders = ["median", "mean"]
    trainer = k.Trainer([], regression=True)
    knots = k.fit_knots(train.values)

    def mae(p, decoder):
        pred = positions(val, p, knots, decoder)
        return float(np.mean(np.abs(pred - val.target.to_numpy())))

    hist = []
    for seed in seeds:
        key = f"pick-{seed}"
        probs = k.load_npz(f"val-preds-{seed}")
        if k.done(key) is None:

            def evaluate(step, key=key, probs=probs, seed=seed):
                p = trainer.probs(valid).astype(np.float32)
                probs[str(step)] = p
                k.keep_npz(f"val-preds-{seed}", probs)
                scores = {d: mae(p, d) for d in decoders}
                k.log(f"{key} step {step} validation MAE {scores}")
                return min(scores.values())

            curve = trainer.fit(key, train, seed, total, cfg, evaluate, every)
            k.keep(key, curve)
        hist.append(probs)
    steps = sorted(map(int, set.intersection(*(set(h) for h in hist))))
    assert total in steps
    candidates = []
    for step in steps:
        prob = np.mean([h[str(step)] for h in hist], axis=0)
        candidates.extend((mae(prob, d), step, d) for d in decoders)
    best, step, decoder = min(candidates)
    pick = {"mae": best, "step": step, "decoder": decoder, "epochs": step / per_epoch, "curve": candidates}
    k.TIMINGS["pick"] = pick
    (k.STATE / "validation.json").write_text(json.dumps(pick, indent=2))
    k.log(f"validation {best:.6g} at {step} with {decoder}")
    del hist, train
    train = data_split(outer, "outer")
    masked = data_split(test, "masked")
    updates = max(1, round(pick["epochs"] * -(-len(train.values) // cfg["batch"])))
    k.TIMINGS["updates"] = updates
    outputs = []
    for seed in seeds:
        key = f"refit-{seed}"
        p = k.done(key)
        if p is None:
            trainer.fit(key, train, seed, updates, cfg)
            p = trainer.probs(masked).astype(np.float32)
            k.keep(key, p)
        outputs.append(p)
    knots = k.fit_knots(train.values)
    pred = positions(test, np.mean(outputs, axis=0, dtype=np.float64), knots, decoder)
    assert pred.shape == (len(test),) and np.isfinite(pred).all()
    return pred, test.entity, test.cutoff
