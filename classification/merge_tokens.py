"""Build a train+val dataset from an existing one by joining its pre-tokenized train and validation caches.

merge_tokens.py <src prefix> <dst prefix> <tokenizer hash> <test timestamp YYYY-MM-DD> <label window days> <work dir>

The joined train split is the source's train rows followed by its validation rows (tokens appended, validation
offsets shifted by train's token total, meta lines appended); validation and test are copied as they are.
Refuses if the validation label window runs past the test timestamp. Writes <dst>/tokens-<hash>/ and <dst>/manifest.json
on relbench-data.
"""

import asyncio
import json
import os
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import outerproduct as op

src, dst, tok_hash, test_ts, days, work = sys.argv[1], sys.argv[2], sys.argv[3], date.fromisoformat(sys.argv[4]), int(sys.argv[5]), Path(sys.argv[6])
SPLITS = ("train", "validation", "test")
SUFFIXES = (".tokens.u32", ".offsets.i64", ".meta.jsonl")


async def download(vol, key, target: Path) -> None:
    response = await vol.get.aio(key)
    with target.open("wb") as stream:
        async for part in response.stream(min_chunk_size=5 * 1024 * 1024):
            stream.write(part)


def anchor(meta_line: str) -> date:
    return date.fromisoformat(json.loads(meta_line)["id"].split("@")[1][:10])


async def main() -> None:
    client = op.OuterProductClient(api_key=os.environ["OUTERPRODUCT_API_KEY"], base_url=os.environ.get("OUTERPRODUCT_BASE_URL", "https://api.outerproduct.com"))
    vol = client.volumes.from_name("relbench-data")
    s_tok, d_tok = f"{src}/tokens-{tok_hash}", f"{dst}/tokens-{tok_hash}"
    work.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(bytes(await (await vol.get.aio(f"{s_tok}/manifest.json")).bytes_async()))
    have = set(manifest["splits"])
    for split in SPLITS:
        if split not in have:
            continue
        for suffix in SUFFIXES:
            path = work / f"{split}{suffix}"
            if not path.exists():
                await download(vol, f"{s_tok}/{split}{suffix}", path)
        print("downloaded", split, flush=True)

    with (work / "validation.meta.jsonl").open() as f:
        val_anchors = [anchor(line) for line in f if line.strip()]
    last_val_end = max(val_anchors) + timedelta(days=days)
    if last_val_end > test_ts:
        sys.exit(f"guard: validation labels run to {last_val_end}, past the {test_ts} test timestamp")
    print(f"validation anchors {min(val_anchors)}..{max(val_anchors)}; labels close by {last_val_end} <= test {test_ts}", flush=True)

    out = work / "merged"
    out.mkdir(exist_ok=True)
    t_off = np.fromfile(work / "train.offsets.i64", dtype=np.int64)
    v_off = np.fromfile(work / "validation.offsets.i64", dtype=np.int64)
    assert t_off[0] == 0 and v_off[0] == 0
    assert (work / "train.tokens.u32").stat().st_size == 4 * int(t_off[-1])
    assert (work / "validation.tokens.u32").stat().st_size == 4 * int(v_off[-1])
    np.concatenate([t_off, v_off[1:] + t_off[-1]]).astype(np.int64).tofile(out / "train.offsets.i64")
    for suffix in (".tokens.u32", ".meta.jsonl"):
        with (out / f"train{suffix}").open("wb") as w:
            for part in ("train", "validation"):
                with (work / f"{part}{suffix}").open("rb") as r:
                    shutil.copyfileobj(r, w, 64 * 1024 * 1024)
    rows = len(t_off) - 1 + len(v_off) - 1
    with (out / "train.meta.jsonl").open() as f:
        meta_rows = sum(1 for line in f if line.strip())
    assert meta_rows == rows, (meta_rows, rows)

    t, v = manifest["splits"]["train"], manifest["splits"]["validation"]
    tokens = int(t_off[-1] + v_off[-1])
    manifest["splits"]["train"] = dict(
        rows=rows, tokens=tokens, max_length=max(t["max_length"], v["max_length"]), mean_length=round(tokens / rows, 2),
        seconds=0, tokens_bytes=4 * tokens, offsets_bytes=8 * (rows + 1), meta_bytes=(out / "train.meta.jsonl").stat().st_size,
    )
    manifest["merged_from"] = f"{src} train + validation"

    for suffix in SUFFIXES:
        await vol.put.aio(f"{d_tok}/train{suffix}", out / f"train{suffix}")
    for split in SPLITS[1:]:
        if split in have:
            for suffix in SUFFIXES:
                await vol.put.aio(f"{d_tok}/{split}{suffix}", work / f"{split}{suffix}")
    await vol.put.aio(f"{d_tok}/manifest.json", (json.dumps(manifest, indent=1) + "\n").encode())
    summary = dict(merged_from=src, rows=dict(train=rows, validation=len(v_off) - 1), last_validation_label_day=str(last_val_end - timedelta(days=1)), test_timestamp=str(test_ts), tokens_dir=f"tokens-{tok_hash}")
    await vol.put.aio(f"{dst}/manifest.json", (json.dumps(summary, indent=1) + "\n").encode())
    listed = [i["path"] async for b in vol.list(f"{dst}/") for i in b]
    print(f"wrote {dst}: train {rows:,} rows ({tokens:,} tokens); {len(listed)} files", flush=True)


asyncio.run(main())
