"""A task's official RelBench splits as decision records under <db>/<task>/ on the data Volume, after the leak audit.

Every row of the task's train, val and test tables goes through the serializer (serializer/)
with every text whole and the given rules. Runs in one OuterProduct CPU Run. Needs OUTERPRODUCT_API_KEY.

    python prep_official.py build rel-f1/driver-dnf --rules question,once,ages,windows,past,focus --detach
    python prep_official.py merge rel-trial/study-outcome rel-trial/study-outcome-full --detach

`merge` writes a train+validation refit dataset: its train.jsonl is the source's train records followed by its
validation records, and its validation and test files are the source's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The Run imports this module from its own source mount; main's image puts the serializer under /app.
SERIALIZER = (HERE if (HERE / "serializer").exists() else Path("/app")) / "serializer"
SOURCE = dict(repository="stanford-star/relbench-v1", revision="21d7284df2a9621c71f21bc4a1a30b7e8effb8dd")
SPLITS = dict(train="train", validation="val", test="test")
WHOLE_AUDIT = 30_000  # task rows up to which the audit checks every record, not a sample
DEFAULT_VOLUME = "relbench-data"


def fetch(root, database, task):
    """RelBench's files for the task at the pinned revision, under `root`; returns the database's folder."""
    import yaml
    from huggingface_hub import hf_hub_download

    def get(name):
        return Path(hf_hub_download(SOURCE["repository"], f"{database}/{name}", repo_type="dataset", revision=SOURCE["revision"], local_dir=root, token=False))

    tables = yaml.safe_load(get("manifest.yaml").read_text())["tables"]
    for name in [f"db/{table}.parquet" for table in tables] + [f"tasks/{task}/{name}" for name in ("manifest.yaml", "train.parquet", "val.parquet", "test.parquet")]:
        get(name)
    return Path(root) / database


def decision(records, spec, row):
    entity, when = row[spec["entity_col"]], row[spec["time_col"]]
    built = records.record(entity, when)
    return dict(
        id=f"{entity}@{when:%Y-%m-%d}", prompt=built["prompt"], criterion=built["criterion"],
        options=built["options"], option_ids=["yes", "no"], answer=0 if row[spec["target_col"]] else 1,
    )  # fmt: skip


def put(folder, name, rows):
    """`rows`, any iterable, as one JSONL file under `folder`, each row written as it comes; what the file holds."""
    path, digest, count, positive, size = folder / name, hashlib.sha256(), 0, 0, 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        for row in rows:
            line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            out.write(line)
            digest.update(line)
            count, positive, size = count + 1, positive + (row["answer"] == 0), size + len(line)
    return dict(rows=count, positive=positive, bytes=size, sha256=digest.hexdigest())


def audit(root, task, rules, rows):
    """The audit's output, and whether every record and format matched."""
    count = "all" if rows <= WHOLE_AUDIT else "100"
    argv = ["audit.py", str(root), task, count]
    code = (
        f"import runpy, sys; sys.path.insert(0, {str(SERIALIZER)!r}); import serialize; serialize.TEXT = 10**9; serialize.RULES = set({list(rules)!r}); "
        f"sys.argv = {argv!r}; runpy.run_path({str(SERIALIZER / 'audit.py')!r}, run_name='__main__')"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"the audit failed:\n{done.stderr[-4000:]}")
    out = done.stdout
    checks = re.findall(r"(\w+): (\d+) of (\d+) records identical[^\n;]*(?:; (\d+) cannot be built from them)?; formats decided alike at (\d+) of (\d+)", out)
    passed = len(checks) == 3 and all(same == total and not failed and alike == times for _, same, total, failed, alike, times in checks)
    return out, passed


def build(payload, work):
    """The task's dataset, built under `work`; returns its folder."""
    import polars as pl
    import yaml

    database, task = payload["task"].split("/")
    rules = payload["rules"]
    folder = work / "out"
    root = fetch(work / "relbench-v1", database, task)
    spec = yaml.safe_load((root / "tasks" / task / "manifest.yaml").read_text())
    frames = {name: pl.read_parquet(root / "tasks" / task / f"{split}.parquet") for name, split in SPLITS.items()}

    out, passed = audit(root, task, rules, sum(frame.height for frame in frames.values()))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "audit.txt").write_text(out)
    print(out, flush=True)
    if not passed:
        raise RuntimeError("the audit found a record or a format that uses rows dated at or after its prediction time")

    sys.path.insert(0, str(SERIALIZER))
    import serialize

    serialize.TEXT, serialize.RULES = 10**9, set(rules)
    records = serialize.Records(root, task)
    files = {}
    for name in [n for n in SPLITS if n in payload["splits"]]:
        began = time.perf_counter()
        rows = (decision(records, spec, row) for row in frames[name].iter_rows(named=True))
        files[f"{name}.jsonl"] = put(folder, f"{name}.jsonl", rows) | dict(seconds=round(time.perf_counter() - began))
        print(f"{name}: {files[f'{name}.jsonl']}", flush=True)
    serializer = dict(text=serialize.TEXT, listed=serialize.LISTED, cell=serialize.CELL, links=serialize.LINKS, top=serialize.TOP, rules=sorted(serialize.RULES))
    span = timedelta(days=int(spec["timedelta"].split()[0]))
    windows = {name: f"{frames[name][spec['time_col']].max() + span:%Y-%m-%d}" for name in ("train", "validation")}
    test_timestamp = f"{datetime.fromisoformat(str(yaml.safe_load((root / 'manifest.yaml').read_text())['test_timestamp'])):%Y-%m-%d}"
    manifest = dict(source=SOURCE | dict(database=database, task=task), files=files, serializer=serializer, last_window_end=windows, test_timestamp=test_timestamp)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return folder


def merge(vol, source, work):
    """The train+validation refit of the dataset at `source` on `vol`, written under `work`; returns its folder."""
    from decision import download_file

    src, folder = work / "source", work / "out"
    for name in ("manifest.json", "train.jsonl", "validation.jsonl", "test.jsonl"):
        download_file(vol, f"{source}/{name}", src / name)
    manifest = json.loads((src / "manifest.json").read_text())
    if manifest["last_window_end"]["validation"] >= manifest["test_timestamp"]:
        raise RuntimeError(f"validation labels close {manifest['last_window_end']['validation']}, not before test_timestamp {manifest['test_timestamp']}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps(manifest | dict(merged_from=source), indent=1) + "\n")
    with (folder / "train.jsonl").open("wb") as out:
        for name in ("train", "validation"):
            data = (src / f"{name}.jsonl").read_bytes()
            out.write(data if not data or data.endswith(b"\n") else data + b"\n")
    for name in ("validation", "test"):
        (src / f"{name}.jsonl").rename(folder / f"{name}.jsonl")
    return folder


def remote_prep_official(client, payload):
    """Build or merge in the Run, then write every file of the dataset to `<prefix>/` on the data Volume."""
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    vol = client.volumes.from_name(payload["volume"])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if payload["command"] == "build":
            folder, prefix = build(payload, work), payload["task"]
        else:
            folder, prefix = merge(vol, payload["source"], work), payload["dest"]
        written = []
        for path in sorted(folder.iterdir()):
            vol.put(f"{prefix}/{path.name}", path)
            written.append(f"{prefix}/{path.name}")
    return {"written": written}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run = argparse.ArgumentParser(add_help=False)
    run.add_argument("--volume", default=DEFAULT_VOLUME, help="The data Volume")
    run.add_argument("--cpu", type=int, default=8)
    run.add_argument("--memory-gib", type=int, default=64)
    run.add_argument("--timeout-hours", type=float, default=12.0)
    run.add_argument("--detach", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("build", parents=[run])
    one.add_argument("task", help="<database>/<task>, e.g. rel-f1/driver-dnf")
    one.add_argument("--rules", required=True, help="Comma-separated serializer RULES (the sweep's data.rules)")
    one.add_argument("--splits", default="train,validation,test", help="Which splits to write")
    two = commands.add_parser("merge", parents=[run])
    two.add_argument("source", help="Prefix of a built dataset, e.g. rel-trial/study-outcome")
    two.add_argument("dest", help="Prefix to write, e.g. rel-trial/study-outcome-full")
    args = parser.parse_args()

    import outerproduct as op

    client = op.OuterProductClient(
        api_key=os.environ.get("OUTERPRODUCT_API_KEY", "").strip(),
        base_url=os.environ.get("OUTERPRODUCT_BASE_URL", "https://api.outerproduct.com").strip(),
    )
    if args.command == "build":
        payload = dict(
            command="build", task=args.task, rules=[r for r in args.rules.split(",") if r], splits=args.splits.split(","),
        )  # fmt: skip
        prefix = args.task
    else:
        payload = dict(command="merge", source=args.source.strip("/"), dest=args.dest.strip("/"))
        prefix = payload["dest"]
    payload["volume"] = args.volume
    img = (
        op.Image.from_registry("python:3.12-slim")
        .with_uv_pip_install("numpy>=2,<3", "polars==2.2.0", "duckdb>=1.1,<2", "pyyaml", "pyarrow", "huggingface-hub", "tzdata")
        .add_local_file(str(HERE / "decision.py"), "/app/decision.py")
        .add_local_dir(str(SERIALIZER), "/app/serializer")
        .add_local_file(str(HERE / "prep_official.py"), "/app/prep_official.py")
    )
    name = f"prep-official-{prefix.replace('/', '-')}"[:60].rstrip("-")
    handle = client.run(
        fn=remote_prep_official,
        args=(payload,),
        image=img,
        name=name,
        cpu=args.cpu,
        memory_bytes=args.memory_gib << 30,
        timeout=int(args.timeout_hours * 3600),
        retry_strategy=op.RetryStrategy(max_attempts=2),
    )
    print(f"submitted {name}: Run {handle.uid}", flush=True)
    if not args.detach:
        print(json.dumps(handle.wait(), indent=2))


if __name__ == "__main__":
    main()
