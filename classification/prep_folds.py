"""rel-avito/user-clicks forward folds (anchors 2015-05-09 and 2015-05-10) and the refit set through anchor 2015-05-10.

  python prep_folds.py labels <dir>
  python prep_folds.py build <dir>
  python prep_folds.py select <dir> <cluster volume> ... [--prefix <run-name prefix>]

labels: relbench's task.make_table, on the database cut at the test timestamp, writes <dir>/fold-2015-05-09.parquet and
<dir>/fold-2015-05-10.parquet (4-day windows that close by 2015-05-14), after checking that it reproduces every hosted
train and validation label. Reads the database, the task manifest and the hosted train and validation tables only.

build: a remote CPU job on relbench-data, once rel-avito/user-clicks-trainval exists.
- rel-avito/user-clicks-folds: validation = both folds, train = trainval's
  (the loader needs one; eval-only runs do not use it). Anchor 05-09's tokens are trainval's own 05-09 rows, after a
  2,000-row sample re-serialized here matches them token for token.
- rel-avito/user-clicks-refit: trainval's train plus anchor 05-10; validation and test as in trainval.
  Asserts it holds every hosted train and validation row with its label, and no id twice.

select: after an eval-only run of config/rel-avito__user-clicks/folds.toml on rel-avito/user-clicks-folds, reads its
runs' predictions/<run>/val-step-<step>.jsonl from the scoring clusters' Volumes and prints, per step, each fold's
seed-mean NLL and their equal-weight mean. --prefix names runs stored under another run-name prefix. S is the step with the lowest mean (an exact tie goes to the
earlier step); the refit trains E = S / 2,724 train epochs = round(E x 5,184) updates on the refit set.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

SOURCE_REPO = "stanford-star/relbench-v1"
SOURCE_REV = "21d7284df2a9621c71f21bc4a1a30b7e8effb8dd"
MODEL = "Qwen/Qwen3.5-2B"
TOK_HASH = "aeba175ade12cd69"
RULES = ["ages", "focus", "grandchildren", "once", "past", "question", "windows"]
FOLD_DAYS = ("2015-05-09", "2015-05-10")
TRAINVAL = "rel-avito/user-clicks-trainval"
FOLDS = "rel-avito/user-clicks-folds"
REFIT = "rel-avito/user-clicks-refit"
SUFFIXES = (".tokens.u32", ".offsets.i64", ".meta.jsonl")
STEPS = (400, 800, 1200, 1600, 2000, 2400, 2800, 5448)
TRAIN_UPDATES_PER_EPOCH = 2724  # rel-avito/user-clicks-train's train at batch 64, which folds.toml trains on
REFIT_UPDATES_PER_EPOCH = 5184  # rel-avito/user-clicks-refit's train at batch 64


def labels(out: Path) -> None:
    import pandas as pd
    import yaml
    from huggingface_hub import hf_hub_download
    from relbench import load_dataset

    def get(name: str) -> Path:
        return Path(hf_hub_download(SOURCE_REPO, f"rel-avito/{name}", repo_type="dataset", revision=SOURCE_REV))

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        ds_dir, task_dir = Path(tmp) / "rel-avito", Path(tmp) / "user-clicks"
        (ds_dir / "db").mkdir(parents=True)
        task_dir.mkdir()
        shutil.copy(get("manifest.yaml"), ds_dir / "manifest.yaml")
        for table in yaml.safe_load((ds_dir / "manifest.yaml").read_text())["tables"]:
            (ds_dir / "db" / f"{table}.parquet").symlink_to(get(f"db/{table}.parquet"))
        shutil.copy(get("tasks/user-clicks/manifest.yaml"), task_dir / "manifest.yaml")
        ds = load_dataset(str(ds_dir))
        db = ds.get_db(upto_test_timestamp=True)
        task = ds.load_task(str(task_dir))

        def table(day: Any) -> Any:
            df = task.make_table(db, pd.DatetimeIndex([pd.Timestamp(day)])).df
            return df.assign(timestamp=pd.to_datetime(df["timestamp"]), num_click=df["num_click"].astype(int))

        for split in ("train", "val"):
            hosted = pd.read_parquet(get(f"tasks/user-clicks/{split}.parquet"))
            hosted = hosted.assign(timestamp=pd.to_datetime(hosted["timestamp"]), num_click=hosted["num_click"].astype(int))
            for day, rows in hosted.groupby("timestamp"):
                both = table(day).merge(rows, on=["UserID", "timestamp"], how="outer", indicator=True)
                assert (both["_merge"] == "both").all() and (both["num_click_x"] == both["num_click_y"]).all(), (split, day)
            print(f"make_table reproduces all {len(hosted):,} hosted {split} rows and labels")
        for day in FOLD_DAYS:
            assert pd.Timestamp(day) + task.timedelta <= ds.test_timestamp, day
            fold = table(day)
            fold.to_parquet(out / f"fold-{day}.parquet", index=False)
            print(f"fold {day}: {len(fold):,} rows, positive rate {fold['num_click'].mean():.4f}")


def remote_prep_folds(client: Any, payload: dict[str, Any]) -> dict[str, Any]:
    for p in ("/app", "/app/serializer"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import numpy as np
    import polars as pl
    import yaml
    from huggingface_hub import hf_hub_download

    import prep_daily as _pd
    from decision import SUPPORTED_MODELS, download_file

    def log(msg: str) -> None:
        print(f"{_pd.now_et()} {msg}", flush=True)

    revision = SUPPORTED_MODELS.get(MODEL)
    assert _pd._tokenizer_hash(MODEL, revision) == TOK_HASH
    vol = client.volumes.from_name("relbench-data")
    workers = int(payload["workers"])

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        hf_root = tmp / "hf"

        def get_hf(name: str) -> Path:
            return Path(hf_hub_download(SOURCE_REPO, f"rel-avito/{name}", repo_type="dataset", revision=SOURCE_REV, local_dir=hf_root, token=False))

        db_manifest = yaml.safe_load(get_hf("manifest.yaml").read_text())
        for tname in db_manifest["tables"]:
            get_hf(f"db/{tname}.parquet")
        for fname in ("manifest.yaml", "train.parquet", "val.parquet"):  # never test.parquet
            get_hf(f"tasks/user-clicks/{fname}")
        db_root = hf_root / "rel-avito"
        for tname in db_manifest["tables"]:  # as prep_daily: list columns joined to strings
            path = db_root / "db" / f"{tname}.parquet"
            schema = pl.scan_parquet(path).collect_schema()
            lists = [c for c in schema.names() if isinstance(schema[c], pl.List)]
            if lists:
                slim = path.with_suffix(".slim.parquet")
                pl.scan_parquet(path).select([pl.col(c).cast(pl.List(pl.String)).list.join(", ").alias(c) if c in lists else pl.col(c) for c in schema.names()]).sink_parquet(slim)
                slim.replace(path)

        folds = {}
        for day, key in payload["labels"].items():
            local = tmp / f"labels-{day}.parquet"
            download_file(vol, key, local)
            folds[day] = pl.read_parquet(local)
            log(f"fold {day}: {folds[day].height:,} rows")

        def read_meta(path: Path) -> list[dict]:
            with path.open() as f:
                return [json.loads(line) for line in f if line.strip()]

        def serialize(frame: Any, name: str) -> Path:
            rows = list(zip(frame["UserID"].to_list(), [f"{t:%Y-%m-%d}" for t in frame["timestamp"].to_list()], frame["num_click"].to_list(), strict=True))
            out = tmp / f"{name}.jsonl"
            ctx = multiprocessing.get_context("spawn")
            with out.open("wb") as f, ctx.Pool(processes=int(payload["serialize_workers"]), initializer=_pd._init_serialize_worker, initargs=(str(db_root), "user-clicks", RULES, [], [], 10**9, 120)) as pool:
                for lines in pool.imap(_pd._serialize_chunk, _pd._iter_chunks(rows, 128), chunksize=1):
                    for line in lines:
                        f.write(line.encode("utf-8"))
            log(f"serialized {name}: {len(rows):,} rows")
            return out

        def tokenize(jsonl: Path, name: str, out_dir: Path) -> dict:
            out_dir.mkdir(parents=True, exist_ok=True)
            return _pd._pretokenize_file(jsonl, out_dir, name, MODEL, revision, workers)

        def concat(parts: list[tuple[Path, str]], out_dir: Path, name: str) -> dict:
            """Concatenate tokenized splits (dir, split name) into out_dir/name.*."""
            out_dir.mkdir(parents=True, exist_ok=True)
            offsets, total, rows, max_len = [np.zeros(1, dtype=np.int64)], 0, 0, 0
            with (out_dir / f"{name}.tokens.u32").open("wb") as tw, (out_dir / f"{name}.meta.jsonl").open("wb") as mw:
                for d, split in parts:
                    off = np.fromfile(d / f"{split}.offsets.i64", dtype=np.int64)
                    assert off[0] == 0 and (d / f"{split}.tokens.u32").stat().st_size == 4 * int(off[-1])
                    offsets.append(off[1:] + total)
                    total += int(off[-1])
                    rows += len(off) - 1
                    max_len = max(max_len, int(np.diff(off).max()))
                    with (d / f"{split}.tokens.u32").open("rb") as r:
                        while chunk := r.read(64 << 20):
                            tw.write(chunk)
                    mw.write((d / f"{split}.meta.jsonl").read_bytes())
            np.concatenate(offsets).astype(np.int64).tofile(out_dir / f"{name}.offsets.i64")
            assert len(read_meta(out_dir / f"{name}.meta.jsonl")) == rows
            return {"rows": rows, "tokens": total, "max_length": max_len, "mean_length": round(total / rows, 2), "seconds": 0,
                    "tokens_bytes": 4 * total, "offsets_bytes": 8 * (rows + 1), "meta_bytes": (out_dir / f"{name}.meta.jsonl").stat().st_size}

        def take(d: Path, split: str, ids: set[str], out_dir: Path, name: str) -> None:
            """Rows of d/split whose id is in ids, in their order, as out_dir/name.*."""
            out_dir.mkdir(parents=True, exist_ok=True)
            off = np.fromfile(d / f"{split}.offsets.i64", dtype=np.int64)
            toks = np.memmap(d / f"{split}.tokens.u32", dtype=np.uint32, mode="r")
            meta = read_meta(d / f"{split}.meta.jsonl")
            keep = [i for i, m in enumerate(meta) if m["id"] in ids]
            parts = [np.asarray(toks[off[i]:off[i + 1]]) for i in keep]
            np.concatenate(parts).tofile(out_dir / f"{name}.tokens.u32")
            np.concatenate([[0], np.cumsum([len(p) for p in parts])]).astype(np.int64).tofile(out_dir / f"{name}.offsets.i64")
            with (out_dir / f"{name}.meta.jsonl").open("w") as f:
                f.writelines(json.dumps(meta[i], ensure_ascii=False) + "\n" for i in keep)

        def put_split(d: Path, name: str, prefix: str, as_name: str | None = None) -> None:
            for suffix in SUFFIXES:
                vol.put(f"{prefix}/tokens-{TOK_HASH}/{as_name or name}{suffix}", d / f"{name}{suffix}")

        src = tmp / "src"
        src.mkdir()
        for suffix in SUFFIXES:
            download_file(vol, f"{TRAINVAL}/tokens-{TOK_HASH}/train{suffix}", src / f"train{suffix}")
        trainval_manifest = json.loads(bytes(vol.get(f"{TRAINVAL}/tokens-{TOK_HASH}/manifest.json").bytes()))
        trainval_meta = read_meta(src / "train.meta.jsonl")
        trainval_ids = {m["id"]: i for i, m in enumerate(trainval_meta)}

        # Anchor 05-09: trainval's own rows, once a re-serialized sample matches them token for token.
        f09 = folds["2015-05-09"]
        ids09 = {f"{u}@2015-05-09" for u in f09["UserID"].to_list()}
        assert ids09 == {i for i in trainval_ids if i.endswith("@2015-05-09")}, "fold 05-09 ids differ from trainval's 05-09 rows"
        tok_dir = tmp / "tok"
        tokenize(serialize(f09.sample(n=min(2000, f09.height), seed=0), "check0509"), "check0509", tok_dir)
        s_off = np.fromfile(tok_dir / "check0509.offsets.i64", dtype=np.int64)
        s_tok = np.fromfile(tok_dir / "check0509.tokens.u32", dtype=np.uint32)
        f_off = np.fromfile(src / "train.offsets.i64", dtype=np.int64)
        f_tok = np.memmap(src / "train.tokens.u32", dtype=np.uint32, mode="r")
        same = 0
        for k, m in enumerate(read_meta(tok_dir / "check0509.meta.jsonl")):
            j = trainval_ids[m["id"]]
            same += int(np.array_equal(s_tok[s_off[k]:s_off[k + 1]], f_tok[f_off[j]:f_off[j + 1]]) and m["answer"] == trainval_meta[j]["answer"])
        assert same == len(s_off) - 1, f"serializer check: {same}/{len(s_off) - 1} rows match trainval's"
        log(f"serializer check: {same}/{len(s_off) - 1} re-serialized 05-09 rows identical to trainval's")
        take(src, "train", ids09, tok_dir, "fold0509")

        # Anchor 05-10.
        tokenize(serialize(folds["2015-05-10"], "fold0510"), "fold0510", tok_dir)

        # Folds dataset.
        val_info = concat([(tok_dir, "fold0509"), (tok_dir, "fold0510")], tok_dir, "validation")
        put_split(src, "train", FOLDS)
        put_split(tok_dir, "validation", FOLDS)
        m = {k: v for k, v in trainval_manifest.items() if k != "splits"}
        m["splits"] = {"train": trainval_manifest["splits"]["train"], "validation": val_info}
        m["built_from"] = "forward folds 05-09 + 05-10 (relbench task.make_table, 4-day windows, database before 05-14)"
        vol.put(f"{FOLDS}/tokens-{TOK_HASH}/manifest.json", (json.dumps(m, indent=1) + "\n").encode())
        log(f"wrote {FOLDS}: validation {val_info['rows']:,} rows")

        # Refit dataset: trainval + anchor 05-10.
        train_info = concat([(src, "train"), (tok_dir, "fold0510")], tok_dir, "refit_train")
        by_id = {}
        for r in read_meta(tok_dir / "refit_train.meta.jsonl"):
            assert r["id"] not in by_id, f"duplicate id {r['id']}"
            by_id[r["id"]] = r["answer"]
        for split in ("train", "val"):
            hosted = pl.read_parquet(db_root / "tasks" / "user-clicks" / f"{split}.parquet")
            for u, t, y in zip(hosted["UserID"].to_list(), hosted["timestamp"].to_list(), hosted["num_click"].to_list(), strict=True):
                rid = f"{u}@{t:%Y-%m-%d}"
                assert by_id.get(rid) == (0 if y else 1), f"hosted {split} row {rid} missing or relabelled"
            log(f"refit set holds all {hosted.height:,} hosted {split} rows with their labels")
        put_split(tok_dir, "refit_train", REFIT, "train")
        for split in ("validation", "test"):
            if split in trainval_manifest["splits"]:
                d = tmp / f"full-{split}"
                d.mkdir()
                for suffix in SUFFIXES:
                    try:
                        download_file(vol, f"{TRAINVAL}/tokens-{TOK_HASH}/{split}{suffix}", d / f"{split}{suffix}")
                        vol.put(f"{REFIT}/tokens-{TOK_HASH}/{split}{suffix}", d / f"{split}{suffix}")
                    except FileNotFoundError:
                        assert suffix != ".meta.jsonl", (split, suffix)
        m = {k: v for k, v in trainval_manifest.items() if k != "splits"}
        m["splits"] = dict(trainval_manifest["splits"], train=train_info)
        m["merged_from"] = f"{TRAINVAL} train + anchor 2015-05-10 (relbench task.make_table, database before 05-14)"
        vol.put(f"{REFIT}/tokens-{TOK_HASH}/manifest.json", (json.dumps(m, indent=1) + "\n").encode())
        summary = {"fold_rows": {"2015-05-09": len(ids09), "2015-05-10": folds["2015-05-10"].height},
                   "refit_train_rows": train_info["rows"], "refit_updates_per_epoch": -(-train_info["rows"] // 64)}
        log(f"done: {summary}")
        return summary


def build(src: Path) -> None:
    import outerproduct as op

    here = Path(__file__).resolve().parent
    client = op.OuterProductClient(api_key=os.environ["OUTERPRODUCT_API_KEY"].strip(), base_url=os.environ.get("OUTERPRODUCT_BASE_URL", "https://api.outerproduct.com").strip())
    vol = client.volumes.from_name("relbench-data")
    keys = {}
    for day in FOLD_DAYS:
        keys[day] = f"{FOLDS}/labels/fold-{day}.parquet"
        vol.put(keys[day], src / f"fold-{day}.parquet")
    img = (
        op.Image.from_registry("python:3.12-slim")
        .with_uv_pip_install("torch", "numpy", "tinker==0.40.1", "httpx", "transformers", "obstore", "tzdata", "polars>=1.0",
                             "duckdb>=1.1,<2", "pyyaml", "pyarrow")
        .add_local_file(str(here / "decision.py"), "/app/decision.py")
        .add_local_dir(str(here / "serializer"), "/app/serializer")
        .add_local_file(str(here / "prep_daily.py"), "/app/prep_daily.py")
    )
    payload = {"labels": keys, "workers": 32, "serialize_workers": 16}
    handle = client.run(fn=remote_prep_folds, args=(payload,), image=img, name="prep-avito-clicks-folds", cpu=32, memory_bytes=128 << 30,
                        timeout=4 * 3600, retry_strategy=op.RetryStrategy(max_attempts=2))
    print(f"submitted prep-avito-clicks-folds: Run {handle.uid}", flush=True)
    print(json.dumps(handle.wait(), indent=1))


def select(src: Path, volumes: list[str], prefix: str | None) -> None:
    import math
    import statistics

    import outerproduct as op
    import polars as pl

    truth = {}
    for day in FOLD_DAYS:
        fold = pl.read_parquet(src / f"fold-{day}.parquet")
        truth |= {f"{u}@{day}": bool(y) for u, y in zip(fold["UserID"].to_list(), fold["num_click"].to_list(), strict=True)}
    client = op.OuterProductClient(api_key=os.environ["OUTERPRODUCT_API_KEY"].strip(), base_url=os.environ.get("OUTERPRODUCT_BASE_URL", "https://api.outerproduct.com").strip())
    vols = [client.volumes.get(uid) for uid in volumes]
    import sweep

    _, found = sweep.runs(Path(__file__).resolve().parent / "config" / "rel-avito__user-clicks" / "folds.toml")
    seeds = [chosen["training.seed"] for _, chosen, _ in found]
    prefix = prefix or found[0][0].removesuffix(f"-{seeds[0]}")

    def predictions(seed: int, step: int) -> list[dict]:
        for vol in vols:
            try:
                data = vol.get(f"predictions/{prefix}-{seed}/val-step-{step}.jsonl").bytes()
            except FileNotFoundError:
                continue
            return [json.loads(line) for line in bytes(data).decode().splitlines() if line.strip()]
        raise FileNotFoundError(f"{prefix}-{seed} step {step} on none of {volumes}")

    rows = []
    for step in STEPS:
        nll = {day: [] for day in FOLD_DAYS}
        for seed in seeds:
            preds = predictions(seed, step)
            assert {p["id"] for p in preds} == set(truth), f"seed {seed} step {step}: ids differ from the folds"
            for day in FOLD_DAYS:
                fold = [p for p in preds if p["id"].endswith(day)]
                yes = [min(max(p["probabilities"][0], 1e-12), 1 - 1e-12) for p in fold]
                nll[day].append(-statistics.fmean(math.log(q if truth[p["id"]] else 1 - q) for p, q in zip(fold, yes, strict=True)))
        means = {day: statistics.fmean(v) for day, v in nll.items()}
        rows.append((statistics.fmean(means.values()), step, means))
        print(f"step {step:>5}  mean {rows[-1][0]:.5f}  " + "  ".join(f"{day} {m:.5f}" for day, m in means.items()))
    crit, s, _ = min(rows)
    e = s / TRAIN_UPDATES_PER_EPOCH
    print(f"S = {s} (mean {crit:.5f}); E = {e:.4f}; --max-updates {round(e * REFIT_UPDATES_PER_EPOCH)}")


if __name__ == "__main__":
    cmd, src = sys.argv[1], Path(sys.argv[2])
    if cmd == "select":
        rest = sys.argv[3:]
        prefix = rest[rest.index("--prefix") + 1] if "--prefix" in rest else None
        select(src, [v for v in rest if v not in ("--prefix", prefix)], prefix)
    else:
        {"labels": labels, "build": build}[cmd](src)
