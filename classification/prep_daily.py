"""Build daily-anchor RelBench training datasets, audit for temporal leaks, and pre-tokenize into relbench-data.

Rebuilds the training label table via the task's own SQL (`tasks/<task>/manifest.yaml`) at daily anchors
spanning `[min_default_train_timestamp, val_timestamp - timedelta]` (stride 1 day), while keeping
validation and test tables untouched (with --official-anchors, uses RelBench's own train [+ val] table instead).
Runs a strict point-in-time leak audit before writing. Runs in an OuterProduct CPU Run; needs OUTERPRODUCT_API_KEY.

Usage:
    python prep_daily.py rel-avito/user-clicks \\
      --dest-prefix rel-avito/user-clicks-daily \\
      --base-prefix rel-avito/user-clicks \\
      --rules question,once,ages,windows,past,focus,grandchildren \\
      --cpu 16 --memory-gib 32 --detach

    python prep_daily.py rel-avito/user-visits \\
      --dest-prefix rel-avito/user-visits-daily \\
      --base-prefix rel-avito/user-visits \\
      --rules question,once,ages,windows,past,focus \\
      --cpu 16 --memory-gib 32 --detach
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import multiprocessing
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

SOURCE_REPO = "stanford-star/relbench-v1"
SOURCE_REV = "21d7284df2a9621c71f21bc4a1a30b7e8effb8dd"
DEFAULT_MODEL = "Qwen/Qwen3.5-2B"
DEFAULT_VOLUME = "relbench-data"

_WORKER_RECORDS: Any = None
_WORKER_TOKENIZER: Any = None


def now_et() -> str:
    return datetime.now(ZoneInfo("America/New_York")).strftime("%I:%M %p ET")


def _drop_table_columns(
    records: Any, drop_cols: set[str], drop_entity_cols: set[str] | None = None
) -> None:
    """Drop specified columns from non-entity (and optional entity) tables, preserving keys/time_col."""
    if not drop_cols and not drop_entity_cols:
        return
    entity_table = records.task["entity_table"]
    ent_set = drop_entity_cols or set()
    for tname, frame in list(records.db.items()):
        tmeta = records.meta[tname]
        keep_keys = {tmeta.get("pkey"), tmeta.get("time_col"), *tmeta.get("fkeys", {})} - {None}
        target_set = ent_set if tname == entity_table else drop_cols
        to_drop = [c for c in frame.columns if c in target_set and c not in keep_keys]
        if to_drop:
            records.db[tname] = frame.drop(to_drop)


def _init_serialize_worker(
    db_root_str: str,
    task: str,
    rules: list[str],
    drop_cols: list[str],
    drop_entity_cols: list[str] | None = None,
    text_cap: int = 10**9,
    cell_cap: int = 120,
) -> None:
    global _WORKER_RECORDS
    os.environ["POLARS_MAX_THREADS"] = "1"
    os.environ["RAYON_NUM_THREADS"] = "1"
    for p in ("/app", "/app/serializer"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import serialize

    serialize.TEXT = int(text_cap)
    serialize.CELL = int(cell_cap)
    serialize.RULES = set(rules)
    records = serialize.Records(Path(db_root_str), task)
    _drop_table_columns(records, set(drop_cols), set(drop_entity_cols or ()))
    _WORKER_RECORDS = records


def _serialize_chunk(rows: list[tuple[Any, str, Any]]) -> list[str]:
    records = _WORKER_RECORDS
    out: list[str] = []
    for entity, when_iso, label in rows:
        when = datetime.fromisoformat(when_iso)
        built = records.record(entity, when)
        rec = {
            "id": f"{entity}@{when:%Y-%m-%d}",
            "prompt": built["prompt"],
            "criterion": built["criterion"],
            "options": built["options"],
            "option_ids": ["yes", "no"],
            "answer": 0 if label else 1,
        }
        out.append(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


def _init_tok_worker(model: str, revision: str | None) -> None:
    global _WORKER_TOKENIZER
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for p in ("/app",):
        if p not in sys.path:
            sys.path.insert(0, p)
    from transformers import AutoTokenizer

    _WORKER_TOKENIZER = AutoTokenizer.from_pretrained(model, revision=revision)


def _tokenize_chunk(lines: list[str]) -> tuple[bytes, list[int], list[str]]:
    from decision import token_ids as encode_record

    tok = _WORKER_TOKENIZER
    tok_parts: list[np.ndarray] = []
    lengths: list[int] = []
    meta_lines: list[str] = []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        row = json.loads(raw)
        ids = encode_record(tok, row)
        tok_parts.append(np.asarray(ids, dtype=np.uint32))
        lengths.append(len(ids))
        meta: dict[str, Any] = {
            "id": row["id"],
            "options": row["options"],
        }
        if "option_ids" in row:
            meta["option_ids"] = row["option_ids"]
        if "answer" in row:
            meta["answer"] = row["answer"]
        if "target" in row:
            meta["target"] = row["target"]
        meta_lines.append(json.dumps(meta, ensure_ascii=False) + "\n")
    joined = np.concatenate(tok_parts).tobytes() if tok_parts else b""
    return joined, lengths, meta_lines


def _iter_chunks(seq: list[Any], chunk_size: int):
    for i in range(0, len(seq), chunk_size):
        yield seq[i : i + chunk_size]


def _iter_line_chunks(path: Path, chunk_size: int = 512):
    buf: list[str] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            buf.append(line)
            if len(buf) >= chunk_size:
                yield buf
                buf = []
    if buf:
        yield buf


def _tokenizer_hash(model: str, revision: str | None) -> str:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    h = hashlib.sha256()
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        try:
            p = hf_hub_download(model, name, revision=revision, token=False)
            h.update(name.encode() + Path(p).read_bytes())
        except EntryNotFoundError:
            pass
    return h.hexdigest()[:16]


def _build_daily_train_table(
    db_root: Path,
    task: str,
    stride_days: int,
    first_anchor: str | None = None,
    include_val: bool = False,
) -> tuple[Any, list[datetime]]:
    """Rebuild the task's train table at stride-day anchors strictly before val_timestamp (or test_timestamp if include_val)."""
    import duckdb
    import polars as pl
    import yaml

    db_manifest = yaml.safe_load((db_root / "manifest.yaml").read_text())
    meta = db_manifest["tables"]
    spec = yaml.safe_load((db_root / "tasks" / task / "manifest.yaml").read_text())
    entity_col = spec["entity_col"]
    time_col = spec["time_col"]
    target_col = spec["target_col"]
    span = timedelta(days=int(spec["timedelta"].split()[0]))

    val_ts = datetime.fromisoformat(str(db_manifest["val_timestamp"]))
    test_ts = datetime.fromisoformat(str(db_manifest["test_timestamp"]))
    orig_train = pl.read_parquet(db_root / "tasks" / task / "train.parquet")
    orig_times = sorted(orig_train[time_col].unique().to_list())
    start_ts = (
        datetime.fromisoformat(first_anchor) if first_anchor else orig_times[0]
    )
    end_ts = (test_ts - span - timedelta(days=1)) if include_val else (val_ts - span)
    if start_ts > end_ts:
        raise ValueError(f"start_ts {start_ts} > end_ts {end_ts}")

    anchors: list[datetime] = []
    cur = start_ts
    while cur <= end_ts:
        anchors.append(cur)
        cur += timedelta(days=stride_days)

    sql = spec["sql"].replace("{timedelta}", spec["timedelta"])
    sql_tables = [
        (name, tmeta, pl.read_parquet(db_root / "db" / f"{name}.parquet"))
        for name, tmeta in meta.items()
        if name in spec["sql"]
    ]
    ent_name = spec["entity_table"]
    ent_meta = meta[ent_name]
    ent_df = pl.read_parquet(db_root / "db" / f"{ent_name}.parquet")
    ent_pkey = ent_meta["pkey"]
    ent_tcol = ent_meta.get("time_col")
    valid_ent_ids: set[Any] | None = None
    if ent_tcol:
        valid_ent_ids = set(
            ent_df.filter(pl.col(ent_tcol) <= test_ts)[ent_pkey].to_list()
        )
    con = duckdb.connect()

    def _register_at(cutoff: datetime) -> None:
        for name, tmeta, raw_df in sql_tables:
            tcol = tmeta.get("time_col")
            df = raw_df.filter(pl.col(tcol) <= cutoff) if tcol else raw_df
            con.register(name, df.to_arrow())

    def _run_sql(times: list[datetime]) -> Any:
        ts_list = ", ".join(f"TIMESTAMP '{t:%Y-%m-%d %H:%M:%S}'" for t in times)
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW timestamps AS SELECT unnest([{ts_list}]) AS timestamp"
        )
        out = con.execute(sql).pl().drop_nulls()
        if valid_ent_ids is not None:
            out = out.filter(pl.col(entity_col).is_in(valid_ent_ids))
        return out

    # Sanity-check: running task SQL at default anchors must match train.parquet (at val_ts)
    # and val.parquet (at test_ts if include_val).
    _register_at(val_ts)
    rebuilt_orig = _run_sql(orig_times)
    a = orig_train.select(
        entity_col, time_col, pl.col(target_col).cast(pl.Int8)
    ).sort(time_col, entity_col)
    b = rebuilt_orig.select(
        entity_col,
        pl.col(time_col).cast(orig_train.schema[time_col]),
        pl.col(target_col).cast(pl.Int8),
    ).sort(time_col, entity_col)
    if not a.equals(b):
        raise RuntimeError(
            f"SQL mismatch against default train.parquet: orig={a.height} vs rebuilt={b.height}"
        )
    if include_val:
        _register_at(test_ts)
        orig_val = pl.read_parquet(db_root / "tasks" / task / "val.parquet")
        val_times = sorted(orig_val[time_col].unique().to_list())
        rebuilt_val = _run_sql(val_times)
        va = orig_val.select(
            entity_col, time_col, pl.col(target_col).cast(pl.Int8)
        ).sort(time_col, entity_col)
        vb = rebuilt_val.select(
            entity_col,
            pl.col(time_col).cast(orig_val.schema[time_col]),
            pl.col(target_col).cast(pl.Int8),
        ).sort(time_col, entity_col)
        if not va.equals(vb):
            raise RuntimeError(
                f"SQL mismatch against default val.parquet: orig={va.height} vs rebuilt={vb.height}"
            )

    daily = _run_sql(anchors).sort(time_col, entity_col)
    con.close()
    return daily, anchors


def _audit_records(
    records: Any,
    train_frame: Any,
    db_root: Path,
    task: str,
    sample_per_time: int = 50,
) -> str:
    """Verify strict temporal isolation across first/middle/last daily train anchors + val + test."""
    import polars as pl

    meta, spec, db = records.meta, records.task, records.db
    entity_col, time_col = spec["entity_col"], spec["time_col"]
    lines: list[str] = []

    splits_frames = {
        "train": train_frame,
        "val": pl.read_parquet(db_root / "tasks" / task / "val.parquet"),
        "test": pl.read_parquet(db_root / "tasks" / task / "test.parquet"),
    }
    for split_name, frame in splits_frames.items():
        times = sorted(frame[time_col].unique().to_list())
        chosen = sorted({times[0], times[len(times) // 2], times[-1]})
        same = total = failed = alike = 0
        for when in chosen:
            cut = copy.copy(records)
            cut.hold(
                {
                    name: frame_t.filter(pl.col(meta[name]["time_col"]) < when)
                    if meta[name]["time_col"]
                    else frame_t
                    for name, frame_t in db.items()
                }
            )
            alike += int(records.decide(when) == cut.decide(when))
            picked = frame.filter(pl.col(time_col) == when)[entity_col]
            sample_keys = picked.sample(
                min(sample_per_time, len(picked)), seed=0
            ).to_list()
            for key in sample_keys:
                total += 1
                try:
                    same += int(records.record(key, when) == cut.record(key, when))
                except (KeyError, ValueError, IndexError, RuntimeError):
                    failed += 1
        msg = (
            f"{split_name}: {same} of {total} records identical when built only from rows "
            f"dated before their prediction time; formats decided alike at {alike} of {len(chosen)} "
            f"prediction times ({len(times)} total anchors)"
        )
        lines.append(msg)
        if same != total or failed != 0 or alike != len(chosen):
            raise RuntimeError(f"Temporal leak audit FAILED: {msg} (failed={failed})")
    return "\n".join(lines) + "\n"


def _pretokenize_file(
    jsonl_path: Path,
    out_dir: Path,
    split_name: str,
    model: str,
    revision: str | None,
    workers: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tok_path = out_dir / f"{split_name}.tokens.u32"
    off_path = out_dir / f"{split_name}.offsets.i64"
    meta_path = out_dir / f"{split_name}.meta.jsonl"

    offsets: list[int] = [0]
    total_tokens = 0
    max_len = 0
    rows = 0

    import prep_daily as _pd

    ctx = multiprocessing.get_context("spawn")
    with (
        tok_path.open("wb") as tok_out,
        meta_path.open("w", encoding="utf-8") as meta_out,
        ctx.Pool(
            processes=workers,
            initializer=_pd._init_tok_worker,
            initargs=(model, revision),
        ) as pool,
    ):
        for tok_bytes, lengths, meta_lines in pool.imap(
            _pd._tokenize_chunk, _iter_line_chunks(jsonl_path, 512), chunksize=2
        ):
            if tok_bytes:
                tok_out.write(tok_bytes)
            for length in lengths:
                total_tokens += length
                offsets.append(total_tokens)
                max_len = max(max_len, length)
            rows += len(lengths)
            meta_out.writelines(meta_lines)

    np.asarray(offsets, dtype=np.int64).tofile(off_path)
    elapsed = time.perf_counter() - t0
    print(
        f"{now_et()} [pretok {split_name}] {rows:,} rows, {total_tokens:,} tok, "
        f"max={max_len:,} ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "rows": rows,
        "tokens": total_tokens,
        "max_length": max_len,
        "mean_length": round(total_tokens / max(rows, 1), 2),
        "seconds": round(elapsed, 2),
        "tokens_bytes": tok_path.stat().st_size,
        "offsets_bytes": off_path.stat().st_size,
        "meta_bytes": meta_path.stat().st_size,
    }


def remote_prep_daily(client: Any, payload: dict[str, Any]) -> dict[str, Any]:
    for p in ("/app", "/app/serializer"):
        if p not in sys.path:
            sys.path.insert(0, p)

    import serialize
    import yaml
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from decision import SUPPORTED_MODELS, download_file, letter_ids

    database, task = payload["task"].split("/", 1)
    dest_prefix = payload["dest_prefix"].strip("/")
    base_prefix = (payload.get("base_prefix") or "").strip("/")
    rules = list(payload["rules"])
    stride_days = int(payload["stride_days"])
    first_anchor = payload.get("first_anchor")
    workers = int(payload["workers"])
    model = payload["model"]
    revision = SUPPORTED_MODELS.get(model)
    tok_hash = _tokenizer_hash(model, revision)
    vol = client.volumes.from_name(payload["volume"])

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        hf_root = tmp_path / "hf"

        def get_hf(name: str) -> Path:
            return Path(
                hf_hub_download(
                    SOURCE_REPO,
                    f"{database}/{name}",
                    repo_type="dataset",
                    revision=SOURCE_REV,
                    local_dir=hf_root,
                    token=False,
                )
            )

        print(f"{now_et()} downloading {database}/{task} from HF...", flush=True)
        drop_tables = set(payload.get("drop_tables") or [])
        drop_cols = list(payload.get("drop_columns") or [])
        drop_entity_cols = list(payload.get("drop_entity_columns") or [])
        text_cap = int(payload.get("text_cap") or 10**9)
        cell_cap = int(payload.get("cell_cap") or 120)
        official_anchors = bool(payload.get("official_anchors", False))
        rebuild_all_splits = bool(payload.get("rebuild_all_splits", False))

        manifest_path = get_hf("manifest.yaml")
        db_manifest = yaml.safe_load(manifest_path.read_text())
        for tname in list(db_manifest["tables"]):
            if tname in drop_tables:
                continue
            get_hf(f"db/{tname}.parquet")
        for fname in ("manifest.yaml", "train.parquet", "val.parquet", "test.parquet"):
            get_hf(f"tasks/{task}/{fname}")
        db_root = hf_root / database
        if drop_tables:
            db_manifest["tables"] = {
                k: v for k, v in db_manifest["tables"].items() if k not in drop_tables
            }
            (db_root / "manifest.yaml").write_text(yaml.safe_dump(db_manifest))
            print(
                f"{now_et()} dropped tables {sorted(drop_tables)} from manifest; remaining={sorted(db_manifest['tables'])}",
                flush=True,
            )

        include_val = bool(payload.get("include_val", False))
        spec = yaml.safe_load((db_root / "tasks" / task / "manifest.yaml").read_text())
        entity_col, time_col, target_col = (
            spec["entity_col"],
            spec["time_col"],
            spec["target_col"],
        )
        import polars as pl

        ent_table = spec["entity_table"]
        drop_set = set(drop_cols)
        drop_ent_set = set(drop_entity_cols)
        for tname, tmeta in db_manifest["tables"].items():
            pq_path = db_root / "db" / f"{tname}.parquet"
            if not pq_path.exists():
                continue
            keep_keys = {
                tmeta.get("pkey"),
                tmeta.get("time_col"),
                *tmeta.get("fkeys", {}),
            } - {None}
            target_set = drop_ent_set if tname == ent_table else drop_set
            schema = pl.scan_parquet(pq_path).collect_schema()
            all_cols = list(schema.names())
            kept_cols = [
                c for c in all_cols if c not in target_set or c in keep_keys
            ]
            list_cols = [
                c for c in kept_cols if isinstance(schema[c], pl.List)
            ]
            if len(kept_cols) < len(all_cols) or list_cols:
                dropped_here = [c for c in all_cols if c not in kept_cols]
                old_mb = pq_path.stat().st_size / 1e6
                slim_path = pq_path.with_suffix(".slim.parquet")
                exprs = [
                    pl.col(c).cast(pl.List(pl.String)).list.join(", ").alias(c)
                    if c in list_cols
                    else pl.col(c)
                    for c in kept_cols
                ]
                pl.scan_parquet(pq_path).select(exprs).sink_parquet(slim_path)
                slim_path.replace(pq_path)
                new_mb = pq_path.stat().st_size / 1e6
                print(
                    f"{now_et()} pre-processed {tname}.parquet: dropped={dropped_here}, "
                    f"joined_lists={list_cols} ({old_mb:.1f} MB -> {new_mb:.1f} MB)",
                    flush=True,
                )
        if official_anchors:
            import polars as pl

            frames = [pl.read_parquet(db_root / "tasks" / task / "train.parquet")]
            if include_val:
                frames.append(pl.read_parquet(db_root / "tasks" / task / "val.parquet"))
            daily_train = pl.concat(frames)
            if first_anchor:
                cutoff = datetime.fromisoformat(first_anchor)
                daily_train = daily_train.filter(pl.col(time_col) >= cutoff)
            daily_train = daily_train.sort(time_col, entity_col)
            anchors = sorted(daily_train[time_col].unique().to_list())
        else:
            print(
                f"{now_et()} rebuilding train table at stride={stride_days}d anchors (include_val={include_val})...",
                flush=True,
            )
            daily_train, anchors = _build_daily_train_table(
                db_root,
                task,
                stride_days=stride_days,
                first_anchor=first_anchor,
                include_val=include_val,
            )
        test_ts = datetime.fromisoformat(str(db_manifest["test_timestamp"]))
        last_window_end = anchors[-1] + timedelta(days=int(spec["timedelta"].split()[0]))
        if last_window_end >= test_ts:
            raise ValueError(f"label window ending {last_window_end} reaches test_timestamp {test_ts}")
        train_pos = int(daily_train[target_col].sum())
        print(
            f"{now_et()} train table: {daily_train.height:,} rows, {train_pos:,} pos "
            f"({100 * train_pos / max(daily_train.height, 1):.2f}%) across {len(anchors)} anchors "
            f"({anchors[0]:%Y-%m-%d}..{anchors[-1]:%Y-%m-%d})",
            flush=True,
        )

        serialize.TEXT = text_cap
        serialize.CELL = cell_cap
        serialize.RULES = set(rules)
        records = serialize.Records(db_root, task)
        _drop_table_columns(records, set(drop_cols), set(drop_entity_cols))

        print(f"{now_et()} running temporal leak audit...", flush=True)
        audit_text = _audit_records(records, daily_train, db_root, task)
        print(audit_text, flush=True)
        vol.put(f"{dest_prefix}/audit.txt", audit_text.encode())

        # Free parent Records before spawning workers so memory stays bounded and Polars
        # Rayon threadpools are never forked.
        del records
        serialize_workers = int(
            payload.get("serialize_workers") or min(workers, 8)
        )
        import prep_daily as _pd

        def _serialize_split(
            split_label: str, frame: Any, out_jsonl: Path
        ) -> tuple[int, str]:
            row_tuples = list(
                zip(
                    frame[entity_col].to_list(),
                    [f"{t:%Y-%m-%d}" for t in frame[time_col].to_list()],
                    frame[target_col].to_list(),
                    strict=True,
                )
            )
            print(
                f"{now_et()} [serialize {split_label}] spawning {serialize_workers} workers for {len(row_tuples):,} rows...",
                flush=True,
            )
            t0 = time.perf_counter()
            ctx = multiprocessing.get_context("spawn")
            cnt = 0
            h = hashlib.sha256()
            with (
                out_jsonl.open("wb") as out_f,
                ctx.Pool(
                    processes=serialize_workers,
                    initializer=_pd._init_serialize_worker,
                    initargs=(
                        str(db_root),
                        task,
                        rules,
                        drop_cols,
                        drop_entity_cols,
                        text_cap,
                        cell_cap,
                    ),
                ) as pool,
            ):
                for chunk_lines in pool.imap(
                    _pd._serialize_chunk, _iter_chunks(row_tuples, 256), chunksize=2
                ):
                    for line in chunk_lines:
                        b = line.encode("utf-8")
                        out_f.write(b)
                        h.update(b)
                        cnt += 1
                    if cnt % 25_000 < len(chunk_lines) and cnt >= 25_000:
                        dt = max(time.perf_counter() - t0, 1e-6)
                        print(
                            f"{now_et()} [serialize {split_label}] {cnt:,}/{len(row_tuples):,} "
                            f"({cnt / dt:,.0f} rows/s)",
                            flush=True,
                        )
            secs = time.perf_counter() - t0
            print(
                f"{now_et()} [serialize {split_label}] done: {cnt:,} rows, "
                f"{out_jsonl.stat().st_size / 1e6:.1f} MB in {secs:.1f}s",
                flush=True,
            )
            return cnt, h.hexdigest()

        train_jsonl = tmp_path / "train.jsonl"
        count, train_sha = _serialize_split("train", daily_train, train_jsonl)
        del daily_train

        print(f"{now_et()} uploading {dest_prefix}/train.jsonl...", flush=True)
        vol.put(f"{dest_prefix}/train.jsonl", train_jsonl)

        # Pre-tokenize train and copy/build val & test splits.
        tok_prefix = f"{dest_prefix}/tokens-{tok_hash}"
        tok_out_dir = tmp_path / "tok"
        tok_out_dir.mkdir(parents=True, exist_ok=True)

        tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        opt_letters = letter_ids(tokenizer)
        manifest: dict[str, Any] = {
            "model": model,
            "revision": revision,
            "tokenizer_hash": tok_hash,
            "option_letters": opt_letters,
            "splits": {},
        }

        train_tok_info = _pretokenize_file(
            train_jsonl, tok_out_dir, "train", model, revision, workers
        )
        train_jsonl.unlink()
        for suffix in (".tokens.u32", ".offsets.i64", ".meta.jsonl"):
            local_out = tok_out_dir / f"train{suffix}"
            vol.put(f"{tok_prefix}/train{suffix}", local_out)
            local_out.unlink()
        manifest["splits"]["train"] = train_tok_info

        if rebuild_all_splits:
            import polars as pl

            for split_name, pq_name in (("validation", "val.parquet"), ("test", "test.parquet")):
                sp_df = pl.read_parquet(db_root / "tasks" / task / pq_name)
                sp_jsonl = tmp_path / f"{split_name}.jsonl"
                _serialize_split(split_name, sp_df, sp_jsonl)
                del sp_df
                vol.put(f"{dest_prefix}/{split_name}.jsonl", sp_jsonl)
                sp_info = _pretokenize_file(
                    sp_jsonl, tok_out_dir, split_name, model, revision, workers
                )
                sp_jsonl.unlink()
                for suffix in (".tokens.u32", ".offsets.i64", ".meta.jsonl"):
                    local_out = tok_out_dir / f"{split_name}{suffix}"
                    vol.put(f"{tok_prefix}/{split_name}{suffix}", local_out)
                    local_out.unlink()
                manifest["splits"][split_name] = sp_info
        else:
            # Copy untouched validation & test splits (and their pre-tokenized caches) from base_prefix.
            base_manifest: dict[str, Any] = {}
            if base_prefix:
                try:
                    base_manifest = json.loads(
                        bytes(
                            vol.get(
                                f"{base_prefix}/tokens-{tok_hash}/manifest.json",
                                options={"if_match": "*"},
                            ).bytes()
                        )
                    )
                except FileNotFoundError:
                    base_manifest = {}

            for split_name in (
                "validation",
                *(() if payload.get("no_test") else ("test",)),
            ):
                copied_jsonl = False
                if base_prefix:
                    try:
                        local_j = tmp_path / f"{split_name}.jsonl"
                        download_file(vol, f"{base_prefix}/{split_name}.jsonl", local_j)
                        vol.put(f"{dest_prefix}/{split_name}.jsonl", local_j)
                        copied_jsonl = True
                    except FileNotFoundError:
                        pass

                if copied_jsonl and split_name in base_manifest.get("splits", {}):
                    for suffix in (".tokens.u32", ".offsets.i64", ".meta.jsonl"):
                        local_f = tmp_path / f"{split_name}{suffix}"
                        download_file(
                            vol,
                            f"{base_prefix}/tokens-{tok_hash}/{split_name}{suffix}",
                            local_f,
                        )
                        vol.put(f"{tok_prefix}/{split_name}{suffix}", local_f)
                        local_f.unlink()
                    manifest["splits"][split_name] = base_manifest["splits"][split_name]
                    (tmp_path / f"{split_name}.jsonl").unlink(missing_ok=True)
                    print(
                        f"{now_et()} copied {split_name} (jsonl + tokens) from {base_prefix}",
                        flush=True,
                    )
                elif copied_jsonl:
                    local_j = tmp_path / f"{split_name}.jsonl"
                    info = _pretokenize_file(
                        local_j, tok_out_dir, split_name, model, revision, workers
                    )
                    local_j.unlink()
                    for suffix in (".tokens.u32", ".offsets.i64", ".meta.jsonl"):
                        local_out = tok_out_dir / f"{split_name}{suffix}"
                        vol.put(f"{tok_prefix}/{split_name}{suffix}", local_out)
                        local_out.unlink()
                    manifest["splits"][split_name] = info
                else:
                    raise RuntimeError(
                        f"Missing {base_prefix}/{split_name}.jsonl; pass a prepared --base-prefix"
                    )

        vol.put(
            f"{tok_prefix}/manifest.json",
            (json.dumps(manifest, indent=2) + "\n").encode(),
        )
        dataset_meta = {
            "source": {
                "repository": SOURCE_REPO,
                "revision": SOURCE_REV,
                "database": database,
                "task": task,
            },
            "base_prefix": base_prefix,
            "dest_prefix": dest_prefix,
            "stride_days": stride_days,
            "official_anchors": official_anchors,
            "drop_tables": sorted(drop_tables),
            "drop_columns": drop_cols,
            "drop_entity_columns": drop_entity_cols,
            "anchors": [f"{a:%Y-%m-%d}" for a in anchors],
            "last_window_end": f"{last_window_end:%Y-%m-%d}",
            "test_timestamp": f"{test_ts:%Y-%m-%d}",
            "rules": sorted(rules),
            "train_rows": count,
            "train_positive": train_pos,
            "train_sha256": train_sha,
            "built": datetime.now(ZoneInfo("America/New_York")).strftime(
                "%Y-%m-%d %I:%M %p ET"
            ),
            "token_manifest": f"{tok_prefix}/manifest.json",
        }
        vol.put(
            f"{dest_prefix}/dataset.json",
            (json.dumps(dataset_meta, indent=2) + "\n").encode(),
        )
        print(f"{now_et()} finished {dest_prefix} ({tok_prefix})", flush=True)
        return dataset_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="<database>/<task>, e.g. rel-avito/user-clicks")
    parser.add_argument("--dest-prefix", required=True, help="Output prefix on --volume")
    parser.add_argument(
        "--base-prefix",
        default="",
        help="Existing prefix on --volume to copy untouched validation/test splits from",
    )
    parser.add_argument(
        "--rules",
        default="question,once,ages,windows,past,focus",
        help="Comma-separated serializer RULES",
    )
    parser.add_argument("--stride-days", type=int, default=1)
    parser.add_argument("--first-anchor", default=None, help="Optional YYYY-MM-DD start anchor")
    parser.add_argument(
        "--include-val",
        action="store_true",
        help="Extend daily anchors through test_timestamp - timedelta - 1d (strictly before test_timestamp)",
    )
    parser.add_argument("--no-test", action="store_true", help="Leave out the test split")
    parser.add_argument(
        "--drop-columns",
        default="",
        help="Comma-separated column names to drop from non-entity tables before serialization",
    )
    parser.add_argument(
        "--drop-entity-columns",
        default="",
        help="Comma-separated column names to drop from the entity table before serialization",
    )
    parser.add_argument(
        "--drop-tables",
        default="",
        help="Comma-separated table names to exclude from manifest/DB before serialization",
    )
    parser.add_argument(
        "--official-anchors",
        action="store_true",
        help="Use official train.parquet (+ val.parquet if --include-val) instead of rebuilding daily SQL",
    )
    parser.add_argument(
        "--rebuild-all-splits",
        action="store_true",
        help="Re-serialize and pre-tokenize validation and test splits too (required when changing prompt format)",
    )
    parser.add_argument("--text-cap", type=int, default=10**9)
    parser.add_argument("--cell-cap", type=int, default=120)
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cpu", type=int, default=16)
    parser.add_argument("--serialize-workers", type=int, default=8)
    parser.add_argument("--memory-gib", type=int, default=48)
    parser.add_argument("--timeout-hours", type=float, default=6.0)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()

    import outerproduct as op

    key = os.environ.get("OUTERPRODUCT_API_KEY", "").strip()
    base = os.environ.get(
        "OUTERPRODUCT_BASE_URL", "https://api.outerproduct.com"
    ).strip()
    client = op.OuterProductClient(api_key=key, base_url=base)

    here = Path(__file__).resolve().parent
    img = (
        op.Image.from_registry("python:3.12-slim")
        .with_uv_pip_install(
            "torch",
            "numpy",
            "tinker==0.40.1",
            "httpx",
            "transformers",
            "obstore",
            "tzdata",
            "polars>=1.0",
            "duckdb>=1.1,<2",
            "pyyaml",
            "pyarrow",
        )
        .add_local_file(str(here / "decision.py"), "/app/decision.py")
        .add_local_dir(str(here / "serializer"), "/app/serializer")
        .add_local_file(str(here / "prep_daily.py"), "/app/prep_daily.py")
    )
    payload = {
        "task": args.task,
        "dest_prefix": args.dest_prefix.strip("/"),
        "base_prefix": (args.base_prefix or args.task).strip("/"),
        "rules": [r.strip() for r in args.rules.split(",") if r.strip()],
        "stride_days": args.stride_days,
        "first_anchor": args.first_anchor,
        "include_val": bool(args.include_val),
        "no_test": bool(args.no_test),
        "drop_columns": [c.strip() for c in args.drop_columns.split(",") if c.strip()],
        "drop_entity_columns": [c.strip() for c in args.drop_entity_columns.split(",") if c.strip()],
        "drop_tables": [t.strip() for t in args.drop_tables.split(",") if t.strip()],
        "official_anchors": bool(args.official_anchors),
        "rebuild_all_splits": bool(args.rebuild_all_splits),
        "text_cap": int(args.text_cap),
        "cell_cap": int(args.cell_cap),
        "volume": args.volume,
        "model": args.model,
        "workers": args.cpu,
        "serialize_workers": args.serialize_workers,
    }
    name = f"prep-daily-{args.dest_prefix.replace('/', '-')}"[:60].rstrip("-")
    handle = client.run(
        fn=remote_prep_daily,
        args=(payload,),
        image=img,
        name=name,
        cpu=args.cpu,
        memory_bytes=args.memory_gib << 30,
        timeout=int(args.timeout_hours * 3600),
        retry_strategy=op.RetryStrategy(max_attempts=2),
    )
    print(f"{now_et()} submitted {name}: Run {handle.uid}", flush=True)
    if not args.detach:
        res = handle.wait()
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
