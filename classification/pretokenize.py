"""Pre-tokenize RelBench JSONL splits on a CPU Run and write uint32 mmap caches into relbench-data.

Writes `<prefix>/tokens-<tok_hash>/`:
  - `manifest.json`
  - `<split>.tokens.u32`   (flat little-endian uint32 token IDs)
  - `<split>.offsets.i64`  (int64 offsets of length N + 1)
  - `<split>.meta.jsonl`   (compact per-row metadata without prompt text)

Needs OUTERPRODUCT_API_KEY. Usage:
    python pretokenize.py rel-avito/user-clicks --detach
    python pretokenize.py rel-avito/user-visits --detach
    python pretokenize.py rel-hm/user-churn --cpu 16 --memory-gib 64 --detach
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

DEFAULT_MODEL = "Qwen/Qwen3.5-2B"
DEFAULT_VOLUME = "relbench-data"
SPLITS = (
    "train",
    "validation",
    "test",
)

_FIELD_SPLIT_RE = re.compile(r" \| (?=[a-zA-Z][a-zA-Z0-9_.]*: )")
_REPEAT_RE = re.compile(r" \(×(\d+)\)$")
_DATE_ROW_RE = re.compile(r"^(- \d{4}-\d{2}-\d{2}(?: \([\d,]+ d\))?)(?:: (.*))?$")

_WORKER_TOKENIZER: Any = None
_WORKER_DROP_COLS: frozenset[str] = frozenset()


def _filter_cells(body: str, drop_cols: frozenset[str]) -> str:
    return " | ".join(
        part
        for part in _FIELD_SPLIT_RE.split(body)
        if part.split(": ", 1)[0] not in drop_cols
    )


def compact_prompt(prompt: str, drop_cols: frozenset[str]) -> str:
    """Drop specified columns from non-entity table sections and re-coalesce repeats."""
    if not drop_cols:
        return prompt
    out: list[str] = []
    in_table = False
    pending_row: tuple[str, int] | None = None

    def flush_row() -> None:
        nonlocal pending_row
        if pending_row is not None:
            text, count = pending_row
            out.append(f"{text} (×{count})" if count > 1 else text)
            pending_row = None

    for line in prompt.splitlines():
        if line.startswith("## "):
            flush_row()
            in_table = (
                ": the entity" not in line
                and not line.startswith("## the question asked at earlier times")
                and not line.startswith("## earlier labels")
                and not line.startswith("## labels known")
            )
            out.append(line)
            continue
        if not in_table:
            out.append(line)
            continue
        if line.startswith(("in every row: ", "in each row below: ")):
            flush_row()
            prefix, body = line.split(": ", 1)
            kept = _filter_cells(body, drop_cols)
            if kept:
                out.append(f"{prefix}: {kept}")
            continue
        if line.startswith("- "):
            m_rep = _REPEAT_RE.search(line)
            count = int(m_rep.group(1)) if m_rep else 1
            core = line[: m_rep.start()] if m_rep else line
            m_date = _DATE_ROW_RE.match(core)
            if m_date:
                head, body = m_date.group(1), m_date.group(2) or ""
                kept = _filter_cells(body, drop_cols) if body else ""
                row_text = f"{head}: {kept}" if kept else head
            else:
                kept = _filter_cells(core[2:], drop_cols)
                row_text = f"- {kept}" if kept else "-"
            if pending_row is not None and pending_row[0] == row_text:
                pending_row = (row_text, pending_row[1] + count)
            else:
                flush_row()
                pending_row = (row_text, count)
            continue
        flush_row()
        if ": " in line and line.split(": ", 1)[0] in drop_cols:
            continue
        out.append(line)
    flush_row()
    return "\n".join(out)


def now_et() -> str:
    return datetime.now(ZoneInfo("America/New_York")).strftime("%I:%M %p ET")


def tokenizer_hash(model: str, revision: str | None) -> str:
    """SHA-256 of the tokenizer files (first 16 hex digits); names the token cache, tokens-<hash>/."""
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


def _init_worker(
    model: str, revision: str | None, drop_cols: tuple[str, ...] = ()
) -> None:
    global _WORKER_TOKENIZER, _WORKER_DROP_COLS
    from transformers import AutoTokenizer

    _WORKER_TOKENIZER = AutoTokenizer.from_pretrained(model, revision=revision)
    _WORKER_DROP_COLS = frozenset(drop_cols)


def _tokenize_chunk(lines: list[str]) -> tuple[bytes, list[int], list[str]]:
    from decision import token_ids as encode_record

    tok = _WORKER_TOKENIZER
    drop_cols = _WORKER_DROP_COLS
    tok_parts: list[np.ndarray] = []
    lengths: list[int] = []
    meta_lines: list[str] = []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        row = json.loads(raw)
        if drop_cols and "prompt" in row:
            row["prompt"] = compact_prompt(row["prompt"], drop_cols)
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
    joined = (
        np.concatenate(tok_parts).tobytes() if tok_parts else b""
    )
    return joined, lengths, meta_lines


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


def pretokenize_split_file(
    jsonl_path: Path,
    out_dir: Path,
    split_name: str,
    model: str,
    revision: str | None,
    workers: int,
    drop_cols: tuple[str, ...] = (),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tok_path = out_dir / f"{split_name}.tokens.u32"
    off_path = out_dir / f"{split_name}.offsets.i64"
    meta_path = out_dir / f"{split_name}.meta.jsonl"

    offsets: list[int] = [0]
    total_tokens = 0
    max_len = 0
    rows = 0

    ctx = multiprocessing.get_context("fork")
    with (
        tok_path.open("wb") as tok_out,
        meta_path.open("w", encoding="utf-8") as meta_out,
        ctx.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(model, revision, drop_cols),
        ) as pool,
    ):
        for tok_bytes, lengths, meta_lines in pool.imap(
            _tokenize_chunk, _iter_line_chunks(jsonl_path, 512), chunksize=2
        ):
            if tok_bytes:
                tok_out.write(tok_bytes)
            for length in lengths:
                total_tokens += length
                offsets.append(total_tokens)
                max_len = max(max_len, length)
            rows += len(lengths)
            meta_out.writelines(meta_lines)
            if rows % 250_000 < len(lengths) and rows >= 250_000:
                dt = max(time.perf_counter() - t0, 1e-6)
                print(
                    f"{now_et()} [{split_name}] {rows:,} rows, {total_tokens:,} tok "
                    f"({rows / dt:,.0f} rows/s, {total_tokens / dt:,.0f} tok/s)",
                    flush=True,
                )

    np.asarray(offsets, dtype=np.int64).tofile(off_path)
    elapsed = time.perf_counter() - t0
    print(
        f"{now_et()} [{split_name}] done: {rows:,} rows, {total_tokens:,} tok, "
        f"max={max_len:,} ({elapsed:.1f}s, {total_tokens / max(elapsed, 1e-6):,.0f} tok/s)",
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


def remote_pretokenize(client: Any, payload: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for p in ("/app",):
        if p not in sys.path:
            sys.path.insert(0, p)

    from transformers import AutoTokenizer

    from decision import (
        SUPPORTED_MODELS,
        download_file,
        letter_ids,
        prompt_text,
        request,
    )

    model = payload["model"]
    revision = SUPPORTED_MODELS.get(model)
    tok_hash = tokenizer_hash(model, revision)
    vol = client.volumes.from_name(payload["volume"])
    prefix = payload["prefix"].strip("/")
    dest_prefix = (payload.get("out_prefix") or prefix).strip("/")
    out_prefix = f"{dest_prefix}/tokens-{tok_hash}"
    drop_cols = tuple(sorted(c.strip() for c in payload.get("drop_columns") or () if c.strip()))
    workers = int(payload["workers"])

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    opt_letters = letter_ids(tokenizer)
    print(
        f"{now_et()} pretokenizing {payload['volume']}/{prefix} -> {out_prefix} "
        f"(model={model}, tok_hash={tok_hash}, workers={workers}, drop_columns={list(drop_cols)})",
        flush=True,
    )

    manifest: dict[str, Any] = {
        "model": model,
        "revision": revision,
        "tokenizer_hash": tok_hash,
        "option_letters": opt_letters,
        "source_prefix": prefix,
        "drop_columns": list(drop_cols),
        "splits": {},
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for split_name in SPLITS:
            src_key = f"{prefix}/{split_name}.jsonl"
            local_jsonl = tmp_path / f"{split_name}.jsonl"
            try:
                print(f"{now_et()} downloading {src_key}...", flush=True)
                download_file(vol, src_key, local_jsonl)
            except FileNotFoundError:
                print(f"{now_et()} skipping missing {src_key}", flush=True)
                continue

            if split_name == "validation" and drop_cols:
                with local_jsonl.open(encoding="utf-8") as stream:
                    for raw in stream:
                        if raw.strip():
                            sample = json.loads(raw)
                            sample["prompt"] = compact_prompt(
                                sample["prompt"], frozenset(drop_cols)
                            )
                            preview = prompt_text(tokenizer, request(sample))
                            vol.put(
                                f"{dest_prefix}/preview-{tok_hash}.txt",
                                preview.encode("utf-8"),
                            )
                            break

            out_dir = tmp_path / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            info = pretokenize_split_file(
                local_jsonl,
                out_dir,
                split_name,
                model,
                revision,
                workers,
                drop_cols=drop_cols,
            )
            local_jsonl.unlink()  # free disk/tmpfs immediately

            for suffix in (".tokens.u32", ".offsets.i64", ".meta.jsonl"):
                local_out = out_dir / f"{split_name}{suffix}"
                dest_key = f"{out_prefix}/{split_name}{suffix}"
                print(
                    f"{now_et()} uploading {dest_key} ({local_out.stat().st_size / 1e6:.1f} MB)...",
                    flush=True,
                )
                vol.put(dest_key, local_out)
                local_out.unlink()
            manifest["splits"][split_name] = info

    manifest_key = f"{out_prefix}/manifest.json"
    vol.put(manifest_key, (json.dumps(manifest, indent=2) + "\n").encode())
    print(f"{now_et()} wrote {manifest_key}", flush=True)
    return {"out_prefix": out_prefix, "manifest": manifest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", help="Dataset prefix in --volume, e.g. rel-avito/user-clicks")
    parser.add_argument(
        "--out-prefix",
        default="",
        help="Destination prefix in --volume (defaults to source prefix)",
    )
    parser.add_argument(
        "--drop-columns",
        default="",
        help="Comma-separated column names to drop from non-entity table sections before tokenizing",
    )
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cpu", type=int, default=16)
    parser.add_argument("--memory-gib", type=int, default=32)
    parser.add_argument("--timeout-hours", type=float, default=6.0)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()

    import outerproduct as op

    key = os.environ.get("OUTERPRODUCT_API_KEY", "").strip()
    base = os.environ.get("OUTERPRODUCT_BASE_URL", "https://api.outerproduct.com").strip()
    client = op.OuterProductClient(api_key=key, base_url=base)

    drop_cols = [c.strip() for c in args.drop_columns.split(",") if c.strip()]
    out_prefix = (args.out_prefix or args.prefix).strip("/")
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
        )
        .add_local_file(str(Path(__file__).resolve().parent / "decision.py"), "/app/decision.py")
    )
    payload = {
        "volume": args.volume,
        "prefix": args.prefix.strip("/"),
        "out_prefix": out_prefix,
        "drop_columns": drop_cols,
        "model": args.model,
        "workers": args.cpu,
    }
    name = f"pretokenize-{out_prefix.replace('/', '-')}"[:60].rstrip("-")
    handle = client.run(
        fn=remote_pretokenize,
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
