"""Run a RelBench sweep on an OuterProduct TrainingCluster (Tinker API).

Every run of a sweep (config/<db>__<task>/<role>.toml over config/base.toml) is a LoRA of the same base model, trained
concurrently on the cluster's warm multi-LoRA trainers (`sample_on_trainers=True`) with an option-only decision
cross-entropy, scored on validation every `every` updates, and its best `test_top` checkpoints and its last scored on
test with sparse `-1`-masked targets. The seeds' checkpoints are then averaged into ensemble-<name>.json. Needs
OUTERPRODUCT_API_KEY (environment or .env).

    python cluster_sweep.py plan      config/<db>__<task>/<role>.toml
    python cluster_sweep.py run       config/<db>__<task>/<role>.toml --remote --detach [options]   # what train.py runs
    python cluster_sweep.py run       config/<db>__<task>/<role>.toml --dry-run

A config's [run] table sets this config's defaults for the options below (data_prefix, max_updates, ...); options
given on the command line override them.

--remote creates the TrainingCluster (unless --cluster-url/--cluster-api-key name one), then runs the sweep client in
an OuterProduct CPU Run (remote_sweep_driver): it reads the dataset from <data-volume>/<data-prefix>/, uploads
its results to results/<name>/<driver run>/ on --volume, and deletes the cluster at the end. --resume-volume (an
earlier cluster's Volume) or --resume-prefix restores saved checkpoints and their cached validation scores into
the new cluster, each run continuing from its latest; --eval-only then scores them without training.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import json
import math
import os
import sys
import time
import tomllib
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import torch

_HERE = Path(__file__).resolve()
# A driver Run imports this module from its own source mount; _driver_image puts the repository's files at /app.
ROOT = _HERE.parent if (_HERE.parent / "config" / "base.toml").exists() else Path("/app")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sweep as legacy_sweep


def now_et() -> str:
    return datetime.now(ZoneInfo("America/New_York")).strftime("%I:%M %p ET")


def lr_schedule_factor(
    step: int, total: int, warmup: int, kind: str = "linear"
) -> float:
    """Linear warmup then linear or cosine decay to zero."""
    if step < warmup:
        return (step + 1) / warmup
    left = max(0.0, (total - step) / max(1, total - warmup))
    return left if kind == "linear" else 0.5 * (1 - math.cos(math.pi * left))


def decision_loss(logprobs, choice, weight):
    """Balanced class-weighted option-only cross entropy at the final prompt position."""
    loss = -(choice * logprobs[-1].log_softmax(-1)).sum() * weight.sum()
    return loss, {"custom/decision:sum": loss}


def parse_sweep(
    path: str | Path,
) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any], dict[str, Any]]]]:
    """Parse sweep.toml with optional [cluster] section while delegating grid expansion to sweep.py."""
    raw = tomllib.loads(Path(path).read_text())
    cluster_cfg = raw.get("cluster", {})
    sweep_cfg, found = legacy_sweep.runs(path)
    sweep_cfg = dict(sweep_cfg) | {"cluster": cluster_cfg}
    return sweep_cfg, found


def build_lora_metadata(settings: dict[str, Any]) -> dict[str, str]:
    """Encode RelBench LoRA settings that stock tinker.types.LoraConfig omits."""
    rank = int(settings["rank"])
    alpha = settings.get("lora_alpha") or 2 * rank
    dropout = float(settings.get("lora_dropout") or 0.0)
    targets = settings.get("lora_targets", "all-linear")
    meta = {
        "lora_alpha": str(alpha),
        "lora_dropout": str(dropout),
    }
    if targets and targets != "all-linear":
        meta["lora_targets"] = (
            json.dumps(list(targets))
            if isinstance(targets, (list, tuple))
            else str(targets)
        )
    return meta


def _sparse_last_row_targets(seq_len: int, option_token_ids: list[int]):
    """Build O(1) sparse CSR TensorData matching TensorData.from_torch_sparse(targets, -1)."""
    from tinker import types

    k = len(option_token_ids)
    if (seq_len + 1) + 2 * k >= seq_len * k:
        targets = torch.full((seq_len, k), -1, dtype=torch.int64)
        targets[-1] = torch.tensor(option_token_ids, dtype=torch.int64)
        return types.TensorData.from_torch(targets)
    return types.TensorData(
        data=np.asarray(option_token_ids, dtype=np.int64),
        dtype="int64",
        shape=[seq_len, k],
        sparse_crow_indices=[0] * seq_len + [k],
        sparse_col_indices=list(range(k)),
    )


def make_training_datum(
    token_ids: list[int],
    option_token_ids: list[int],
    wanted: list[float],
    scaled_weight: float,
    *,
    dense_targets: bool = False,
):
    """Build a Tinker Datum with O(1) `-1`-masked 2-D target_tokens (unless dense_targets=True)."""
    from tinker import types

    if dense_targets:
        targets = torch.tensor(
            [option_token_ids] * len(token_ids), dtype=torch.int64
        )
        target_data = types.TensorData.from_torch(targets)
    else:
        target_data = _sparse_last_row_targets(
            len(token_ids), option_token_ids
        )
    return types.Datum(
        model_input=types.ModelInput.from_ints(token_ids),
        loss_fn_inputs={
            "target_tokens": target_data,
            "choice": types.TensorData.from_torch(
                torch.tensor(wanted, dtype=torch.float32)
            ),
            "weight": types.TensorData.from_torch(
                torch.tensor([scaled_weight], dtype=torch.float32)
            ),
        },
    )


class MmapTokenIds:
    """Zero-copy np.memmap indexable sequence of pre-tokenized uint32 prompt token lists."""

    def __init__(self, tokens_path: Path, offsets_path: Path) -> None:
        self._tokens = np.memmap(tokens_path, dtype=np.uint32, mode="r")
        self._offsets = np.memmap(offsets_path, dtype=np.int64, mode="r")

    def __len__(self) -> int:
        return max(0, len(self._offsets) - 1)

    def __getitem__(self, index: int) -> list[int]:
        s = int(self._offsets[index])
        e = int(self._offsets[index + 1])
        return self._tokens[s:e].tolist()

    @property
    def total_tokens(self) -> int:
        return int(self._offsets[-1]) if len(self._offsets) else 0

    @property
    def max_length(self) -> int:
        if len(self._offsets) < 2:
            return 0
        return int(np.max(np.diff(self._offsets)))


@dataclass
class TokenizedSplit:
    rows: Any
    token_ids: Any
    eval_requests: list[tuple[Any, Any]] | None = None

    @property
    def total_tokens(self) -> int:
        if isinstance(self.token_ids, MmapTokenIds):
            return self.token_ids.total_tokens
        return sum(len(ids) for ids in self.token_ids)

    @property
    def max_length(self) -> int:
        if isinstance(self.token_ids, MmapTokenIds):
            return self.token_ids.max_length
        return max((len(ids) for ids in self.token_ids), default=0)


def tokenizer_hash_for(model: str, revision: str | None) -> str:
    """SHA-256 of the tokenizer files (first 16 hex digits); names the token cache, tokens-<hash>/."""
    import hashlib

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


def load_pretokenized_splits(
    data_vol: Any,
    data_prefix: str,
    tok_hash: str,
    dest_dir: Path,
) -> tuple[TokenizedSplit, TokenizedSplit, TokenizedSplit | None, list[list[dict[str, Any]]]] | None:
    """Download and mmap pre-tokenized splits from `<data_prefix>/tokens-<tok_hash>/` if present."""
    from decision import download_file

    tok_prefix = f"{data_prefix}/tokens-{tok_hash}"
    try:
        manifest = json.loads(bytes(data_vol.get(f"{tok_prefix}/manifest.json").bytes()))
    except FileNotFoundError:
        return None

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"{now_et()} using pre-tokenized mmap cache {tok_prefix} "
        f"(splits={list(manifest.get('splits', {}))})",
        flush=True,
    )

    def _download_with_retry(key: str, dst: Path, attempts: int = 4) -> None:
        for attempt in range(1, attempts + 1):
            try:
                download_file(data_vol, key, dst)
                return
            except Exception as exc:
                if attempt == attempts:
                    raise
                wait = 2.0 * attempt
                print(
                    f"{now_et()} retrying download {key} ({attempt}/{attempts}) after {exc}; sleeping {wait:.0f}s",
                    flush=True,
                )
                time.sleep(wait)

    def fetch_split(name: str, *, lazy_meta: bool = False) -> TokenizedSplit | None:
        if name not in manifest.get("splits", {}):
            return None
        tok_p = dest_dir / f"{name}.tokens.u32"
        off_p = dest_dir / f"{name}.offsets.i64"
        meta_p = dest_dir / f"{name}.meta.jsonl"
        for src_suffix, dst in (
            (".tokens.u32", tok_p),
            (".offsets.i64", off_p),
            (".meta.jsonl", meta_p),
        ):
            _download_with_retry(f"{tok_prefix}/{name}{src_suffix}", dst)
        if lazy_meta and meta_p.stat().st_size > 200 * 1024 * 1024:
            rows: Any = IndexedJsonlRecords(meta_p)
        else:
            with meta_p.open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
        return TokenizedSplit(rows=rows, token_ids=MmapTokenIds(tok_p, off_p))

    train_split = fetch_split("train", lazy_meta=True)
    val_split = fetch_split("validation")
    if train_split is None or val_split is None:
        return None
    test_split = fetch_split("test")
    return train_split, val_split, test_split


def make_eval_datum(token_ids: list[int], option_token_ids: list[int]):
    """Build a zero-weight Tinker Datum for batched forward_only logprob scoring."""
    return make_training_datum(
        token_ids,
        option_token_ids,
        [0.0] * len(option_token_ids),
        0.0,
    )


def tokenize_split(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    option_letters: list[int],
    *,
    for_eval: bool = False,
) -> TokenizedSplit:
    from decision import token_ids as encode_record

    encoded = [encode_record(tokenizer, row) for row in rows]
    return TokenizedSplit(rows=rows, token_ids=encoded, eval_requests=None)


class IndexedJsonlRecords:
    """Memory-light byte-offset indexed JSONL reader for multi-GB training splits."""

    def __init__(self, path: Path) -> None:
        from array import array

        self.path = str(path)
        self._starts = array("Q")
        self._ends = array("Q")
        self._fd: int | None = None
        with path.open("rb") as stream:
            offset = 0
            for raw in stream:
                length = len(raw)
                if raw.strip():
                    self._starts.append(offset)
                    self._ends.append(offset + length)
                offset += length

    def __len__(self) -> int:
        return len(self._starts)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDONLY)
        start = self._starts[index]
        end = self._ends[index]
        return json.loads(os.pread(self._fd, end - start, start))

    def __iter__(self):
        with open(self.path, encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if line:
                    yield json.loads(line)


def training_item(
    row: dict[str, Any],
    cached_ids: list[int] | None,
    tokenizer: Any,
    option_letters: list[int],
    class_weights: dict[str, float] | None,
) -> tuple[list[int], list[int], list[float], float]:
    """A training row's token IDs, option letters, target and loss weight, in the record's own option order."""
    from decision import target
    from decision import token_ids as encode_record

    chosen_row = row
    ids = cached_ids if cached_ids is not None else encode_record(tokenizer, row)
    wanted = target(chosen_row)
    weight = (
        sum(
            p * class_weights[oid]
            for oid, p in zip(chosen_row["option_ids"], wanted, strict=True)
        )
        if class_weights is not None
        else 1.0
    )
    return (
        ids,
        option_letters[: len(chosen_row["options"])],
        wanted,
        float(weight),
    )


async def score_split_forward(
    training_client: Any,
    loss_handle: Any,
    split: TokenizedSplit,
    option_letters: list[int],
    class_weights: dict[str, float] | None,
    *,
    batch_size: int = 64,
    in_flight: int = 16,
) -> tuple[dict[str, float], list[dict[str, Any]], float]:
    """Score a split via batched `forward_only=True` binary Protobuf RPCs (no grad, no dropout)."""
    from decision import choice, correction, probabilities, target
    from decision import metric as decision_metric

    began = time.perf_counter()
    raw_lps: list[list[float]] = []
    pending_futs: deque[Any] = deque()
    loss_cfg = {"loss_id": loss_handle.loss_id}
    n_rows = len(split.rows)

    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        datums = [
            make_eval_datum(
                split.token_ids[i],
                option_letters[: len(split.rows[i]["options"])],
            )
            for i in range(start, end)
        ]
        pending_futs.append(training_client.forward(datums, "custom", loss_cfg))
        if len(pending_futs) >= in_flight:
            res = await pending_futs.popleft()
            for out in res.loss_fn_outputs:
                raw_lps.append(out["logprobs"].to_numpy()[-1].tolist())
    while pending_futs:
        res = await pending_futs.popleft()
        for out in res.loss_fn_outputs:
            raw_lps.append(out["logprobs"].to_numpy()[-1].tolist())

    elapsed = time.perf_counter() - began
    predictions: list[dict[str, Any]] = []
    targets_list: list[list[float]] = []
    probs_list: list[list[float]] = []
    for row, values in zip(split.rows, raw_lps, strict=True):
        values = values[: len(row["options"])]
        if class_weights is not None:
            shifts = correction(row, class_weights)
            values = [v - s for v, s in zip(values, shifts, strict=True)]
        probs = probabilities(values)
        predictions.append(
            {
                "id": row["id"],
                "prediction": choice(row, values),
                "probabilities": probs,
            }
        )
        probs_list.append(probs)
        targets_list.append(target(row))

    metrics = {
        "accuracy": float(
            decision_metric("accuracy", targets_list, probs_list)
        ),
        "nll": float(
            sum(
                -sum(
                    w * math.log(max(p, 1e-12))
                    for w, p in zip(t, pr, strict=True)
                )
                for t, pr in zip(targets_list, probs_list, strict=True)
            )
            / len(split.rows)
        ),
    }
    if all(len(row["options"]) == 2 for row in split.rows):
        labels = [t[0] >= 0.5 for t in targets_list]
        if any(labels) and not all(labels):
            metrics["auc"] = float(
                decision_metric("auc", targets_list, probs_list)
            )
    return metrics, predictions, elapsed


def write_predictions(path: Path, predictions: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(entry) + "\n" for entry in predictions))


def equal_blend(members: list[np.ndarray], combine: str) -> np.ndarray:
    """The unweighted mean of the members' option probabilities, or with "logit" of their log probabilities, normalized."""
    if combine == "probability":
        return sum(members) / len(members)
    mean = sum(np.log(np.clip(m, 1e-12, 1)) for m in members) / len(members)
    mean = np.exp(mean - mean.max(axis=1, keepdims=True))
    return mean / mean.sum(axis=1, keepdims=True)


def compute_local_ensemble(
    sweep_cfg: dict[str, Any],
    found: list[tuple[str, dict[str, Any], dict[str, Any]]],
    run_outputs: dict[str, dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    """ensemble-<name>.json: each seed's best validation checkpoint (the later on a tie) with its scores alone, and the
    equal-weight probability and logit means of those checkpoints; ensemble-<name>-test.jsonl: the means' test
    probabilities. A refit scores only its last checkpoint, so that is the one chosen."""
    from decision import metric, target

    path = out_dir / f"ensemble-{sweep_cfg['name']}.json"
    if path.exists() or len(found) < 2:
        return

    def load_preds(paths: dict[int, Path]) -> dict[int, np.ndarray]:
        return {
            int(step): np.array([json.loads(line)["probabilities"] for line in p.read_text().splitlines()])
            for step, p in paths.items()
        }

    val_targets = np.array([target(row) for row in val_rows])
    test_targets = np.array([target(row) for row in test_rows]) if test_rows else None
    predictions = {run: load_preds(run_outputs[run]["val_pred_paths"]) for run, _, _ in found}
    tested = {run: load_preds(run_outputs[run]["test_pred_paths"]) for run, _, _ in found}
    single = {
        run: max(steps, key=lambda step: (metric("auc", val_targets, steps[step]), step))
        for run, steps in predictions.items()
    }

    def scored(chosen: dict[str, int], found_preds: dict[str, dict[int, np.ndarray]], wanted, combine: str) -> float | None:
        if wanted is None or any(step not in found_preds.get(run, {}) for run, step in chosen.items()):
            return None
        return float(metric("auc", wanted, equal_blend([found_preds[run][step] for run, step in chosen.items()], combine)))

    summary: dict[str, Any] = {
        "single": {
            run: {
                "step": step,
                "validation": scored({run: step}, predictions, val_targets, "probability"),
                "test": scored({run: step}, tested, test_targets, "probability"),
            }
            for run, step in single.items()
        },
        "equal": {
            combine: {
                "validation": scored(single, predictions, val_targets, combine),
                "test": scored(single, tested, test_targets, combine),
            }
            for combine in ("probability", "logit")
        },
    }
    if test_targets is not None and all(step in tested[run] for run, step in single.items()):
        print(
            f"{now_et()} equal-weight {len(single)}-seed average TEST: "
            f"prob={summary['equal']['probability']['test']:.4f}, logit={summary['equal']['logit']['test']:.4f}",
            flush=True,
        )
        written = {
            f"equal/{combine}": equal_blend([tested[run][step] for run, step in single.items()], combine)
            for combine in ("probability", "logit")
        }
        write_predictions(
            out_dir / f"ensemble-{sweep_cfg['name']}-test.jsonl",
            [{"id": row["id"]} | {name: probs[i].tolist() for name, probs in written.items()} for i, row in enumerate(test_rows)],
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1) + "\n")


async def run_sweep_async(
    sweep_cfg: dict[str, Any],
    found: list[tuple[str, dict[str, Any], dict[str, Any]]],
    *,
    cluster_url: str,
    cluster_api_key: str,
    train_rows: Any,
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    tokenizer: Any,
    out_dir: Path,
    in_flight: int = 3,
    chunk_size: int = 8,
    eval_concurrency: int = 32,
    eval_batch_size: int = 64,
    eval_in_flight: int = 16,
    stagger_seconds: float = 0.0,
    gpu_count_for_cost: int = 1,
    gpu_type: str = "H100",
    max_updates: int | None = None,
    state_every: int = 300,
    early_stop_nll_pct: float = 0.0,
    early_stop_ema_alpha: float = 0.3,
    op_client: Any = None,
    cluster_vol: Any = None,
    pretokenized: tuple[TokenizedSplit, TokenizedSplit, TokenizedSplit | None]
    | None = None,
    resume_checkpoints: dict[str, dict[int, str]] | None = None,
    eval_only: bool = False,
    select_by: str = "auc",
) -> dict[str, Any]:
    """Run all grid runs concurrently on the Training Cluster, score checkpoints, and write results."""
    import httpx
    import tinker
    from tinker import types

    from decision import balanced_weights, letter_ids
    from decision import updates as epoch_updates

    transient = (
        tinker.RequestFailedError,
        tinker.APIError,
        httpx.HTTPError,
        RuntimeError,
        TimeoutError,
    )

    def _is_transient(error: Exception) -> bool:
        if isinstance(error, transient):
            return True
        msg = str(error).lower()
        if isinstance(error, (ValueError, RuntimeError)):
            return any(
                tok in msg
                for tok in (
                    "404",
                    "no session",
                    "no request",
                    "try_again",
                    "another server",
                    "holder is closed",
                    "no training client",
                )
            )
        return False

    service_lock = asyncio.Lock()
    service_gen = 0

    async def reset_service(expected_gen: int, reason: str) -> None:
        nonlocal service, loss_handle, service_gen
        async with service_lock:
            if service_gen != expected_gen:
                return
            print(
                f"{now_et()} recreating Tinker ServiceClient session after {reason}...",
                flush=True,
            )
            with contextlib.suppress(Exception):
                service.holder.close()
            last_err: Exception | None = None
            for attempt in range(1, 13):
                try:
                    new_service = tinker.ServiceClient(
                        base_url=cluster_url, api_key=cluster_api_key
                    )
                    new_loss = await new_service.create_custom_loss(
                        decision_loss, {"logprobs": 2, "choice": 1, "weight": 1}
                    )
                    service = new_service
                    loss_handle = new_loss
                    service_gen += 1
                    return
                except Exception as exc:
                    last_err = exc
                    wait = min(30, 5 * attempt)
                    print(
                        f"{now_et()} reset_service attempt {attempt}/12 failed ({exc}); retrying in {wait}s...",
                        flush=True,
                    )
                    with contextlib.suppress(Exception):
                        new_service.holder.close()  # type: ignore[possibly-undefined]
                    await asyncio.sleep(wait)
            assert last_err is not None
            raise last_err

    option_letters = letter_ids(tokenizer)
    if pretokenized is not None:
        train_split, val_split, test_split = pretokenized
        longest = max(
            train_split.max_length,
            val_split.max_length,
            test_split.max_length if test_split else 0,
        )
        print(
            f"{now_et()} loaded pre-tokenized mmap: train {len(train_rows):,} rows ({train_split.total_tokens:,} tok, "
            f"mean {train_split.total_tokens / max(len(train_rows), 1):.0f}, max {longest:,}), "
            f"val {len(val_rows):,} rows ({val_split.total_tokens:,} tok)",
            flush=True,
        )
    else:
        lazy_train = isinstance(train_rows, IndexedJsonlRecords)
        print(
            f"{now_et()} tokenizing {len(train_rows):,} train ({'lazy' if lazy_train else 'eager'}), "
            f"{len(val_rows):,} val, {len(test_rows):,} test rows...",
            flush=True,
        )
        train_split = (
            None
            if lazy_train
            else tokenize_split(
                train_rows, tokenizer, option_letters, for_eval=False
            )
        )
        val_split = tokenize_split(
            val_rows, tokenizer, option_letters, for_eval=True
        )
        test_split = (
            tokenize_split(test_rows, tokenizer, option_letters, for_eval=True)
            if test_rows
            else None
        )
        longest = max(
            ([train_split.max_length] if train_split else [])
            + [val_split.max_length]
            + ([test_split.max_length] if test_split else [])
        )
        if train_split is not None:
            print(
                f"{now_et()} tokenized: train {train_split.total_tokens:,} tok "
                f"(mean {train_split.total_tokens / len(train_rows):.0f}, max {longest:,}), "
                f"val {val_split.total_tokens:,} tok",
                flush=True,
            )
        else:
            print(
                f"{now_et()} tokenized val ({val_split.total_tokens:,} tok, max {longest:,}) "
                f"and test ({test_split.total_tokens if test_split else 0:,} tok); train lazy-tokenized per batch",
                flush=True,
            )

    service = tinker.ServiceClient(
        base_url=cluster_url, api_key=cluster_api_key
    )
    try:
        loss_handle = await service.create_custom_loss(
            decision_loss, {"logprobs": 2, "choice": 1, "weight": 1}
        )

        async def score_client_with_retry(
            tc: Any,
            *,
            split: TokenizedSplit,
            class_weights: dict[str, float] | None,
            label: str,
            state_path: str | None = None,
            base_model: str | None = None,
            attempts: int = 8,
        ) -> tuple[dict[str, float], list[dict[str, Any]], float]:
            active_tc = tc
            need_reset_gen: int | None = None
            reset_reason = ""
            for attempt in range(1, attempts + 1):
                gen = service_gen
                try:
                    if need_reset_gen is not None:
                        await reset_service(need_reset_gen, reset_reason)
                        need_reset_gen = None
                    if active_tc is None and state_path is not None and base_model is not None:
                        active_tc = await service.create_training_client_from_state(
                            state_path, base_model=base_model
                        )
                    return await score_split_forward(
                        active_tc,
                        loss_handle,
                        split,
                        option_letters,
                        class_weights,
                        batch_size=eval_batch_size,
                        in_flight=eval_in_flight,
                    )
                except Exception as error:
                    if not _is_transient(error) or attempt == attempts:
                        raise
                    err_low = str(error).lower()
                    dead_client = any(
                        tok in err_low
                        for tok in (
                            "no session",
                            "another server",
                            "holder is closed",
                            "no training client",
                        )
                    ) or isinstance(error, (tinker.APIError, ValueError))
                    if dead_client and (state_path is None or base_model is None):
                        raise
                    print(
                        f"{now_et()} {label} forward eval interrupted ({error}); retrying ({attempt}/{attempts})...",
                        flush=True,
                    )
                    if dead_client:
                        need_reset_gen = gen
                        reset_reason = str(error)[:120]
                    if state_path is not None and base_model is not None:
                        active_tc = None
                    await asyncio.sleep(15)
            raise AssertionError("unreachable")

        # Resolve class weights per unique setting once.
        cw_cache: dict[str | None, dict[str, float] | None] = {}
        for _, _, settings in found:
            cw_setting = (
                None
                if settings.get("class_weights") in (None, "none")
                else settings["class_weights"]
            )
            if cw_setting not in cw_cache:
                cw_cache[cw_setting] = (
                    balanced_weights(train_rows) if cw_setting == "balanced" else None
                )

        # Score untrained base model once per (model, class_weights) using batched forward_only
        # on a freshly initialized LoRA client (B=0 at init => exact base model output).
        untrained: dict[tuple[str, str | None], dict[str, Any]] = {}
        wall_start = time.perf_counter()
        score_tokens_total = 0
        score_seconds_total = 0.0

        for model_name, cw_setting in dict.fromkeys(
            (
                s["model"],
                None
                if s.get("class_weights") in (None, "none")
                else s["class_weights"],
            )
            for _, _, s in found
        ):
            base_tc = await service.create_lora_training_client(
                model_name,
                rank=int(found[0][2]["rank"]),
                seed=0,
                train_mlp=True,
                train_attn=True,
                user_metadata={"lora_alpha": "64", "lora_dropout": "0.0"},
            )
            val_metrics, _, val_secs = await score_client_with_retry(
                base_tc,
                split=val_split,
                class_weights=cw_cache[cw_setting],
                label=f"untrained {model_name} val",
            )
            score_tokens_total += val_split.total_tokens
            score_seconds_total += val_secs
            untrained[(model_name, cw_setting)] = {
                "validation": val_metrics,
                "test": None,
            }
            print(
                f"{now_et()} untrained {model_name}: val AUC {val_metrics.get('auc', float('nan')):.4f} "
                f"({val_secs:.1f}s, {val_split.total_tokens / max(val_secs, 1e-6):,.0f} tok/s)",
                flush=True,
            )

        stats: dict[str, Any] = {
            "train_tokens": 0,
            "train_examples": 0,
            "train_updates": 0,
            "score_tokens": score_tokens_total,
            "score_seconds": score_seconds_total,
        }
        # Track per-step val AUCs across all seeds so the driver Run can log live eval/* charts.
        step_val_aucs: dict[int, dict[str, float]] = {}
        step_val_nlls: dict[int, dict[str, float]] = {}

        async def log_run_metric(
            metrics: dict[str, float], step: int
        ) -> None:
            if op_client is None or not getattr(op_client, "run_uid", None):
                return
            with contextlib.suppress(Exception):
                await op_client.log.aio(metrics, step=step)

        if untrained:
            first_untrained = next(iter(untrained.values()))["validation"]
            if "auc" in first_untrained:
                await log_run_metric(
                    {
                        "eval/val_auc_mean": float(first_untrained["auc"]),
                        "eval/val_auc_best": float(first_untrained["auc"]),
                        "eval/val_nll_mean": float(
                            first_untrained.get("nll", 0.0)
                        ),
                    },
                    step=0,
                )

        async def run_one(
            index: int,
            run_name: str,
            chosen: dict[str, Any],
            settings: dict[str, Any],
        ) -> dict[str, Any]:
            if stagger_seconds > 0 and index > 0:
                await asyncio.sleep(stagger_seconds * index)

            cw_setting = (
                None
                if settings.get("class_weights") in (None, "none")
                else settings["class_weights"]
            )
            cw = cw_cache[cw_setting]
            rank = int(settings["rank"])
            seed = int(settings.get("seed", 42))
            epochs = int(settings.get("epochs", 3))
            batch_size = int(settings.get("batch_size", 32))
            base_lr = float(settings["rate"])
            warmup_fraction = float(settings.get("warmup_fraction", 0.05))
            schedule_kind = str(settings.get("lr_schedule", "linear"))
            weight_decay = float(settings.get("weight_decay", 0.0))
            every = int(settings.get("every", 100))
            test_top = int(settings.get("test_top", 1))

            all_batches: list[tuple[int, np.ndarray]] = []
            for epoch in range(epochs):
                for batch in epoch_updates(
                    len(train_rows), batch_size, seed, epoch
                ):
                    if len(batch) > 0:
                        all_batches.append((epoch, batch))
            if max_updates is not None:
                all_batches = all_batches[:max_updates]
            total = len(all_batches)
            warmup = round(total * warmup_fraction)

            run_dir = out_dir / "cluster" / run_name
            pred_dir = run_dir / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)

            val_scores: dict[int, dict[str, float]] = {}
            val_pred_paths: dict[int, Path] = {}
            checkpoint_paths: dict[int, str] = {}
            eval_tasks: list[asyncio.Task[None]] = []
            pending: deque[tuple[int, list[Any], Any]] = deque()
            early_stopped = False
            early_stop_step: int | None = None
            run_tokens = 0
            run_examples = 0
            run_train_start = time.perf_counter()

            recent_losses: deque[float] = deque(maxlen=25)
            last_log_step = 0
            last_state_path: str | None = None
            last_state_step = 0
            client: Any = None
            lora_meta = build_lora_metadata(settings)

            async def drain_one() -> float:
                nonlocal last_log_step
                step_done, fb_futs, opt_fut = pending.popleft()
                step_loss = 0.0
                for fut in fb_futs:
                    res = await fut
                    step_loss += float(res.metrics.get("loss:sum", 0.0))
                await opt_fut
                recent_losses.append(step_loss)
                if index == 0 and (
                    step_done == 1
                    or step_done - last_log_step >= 25
                    or step_done == total
                ):
                    last_log_step = step_done
                    dt = max(time.perf_counter() - run_train_start, 1e-6)
                    avg_loss = sum(recent_losses) / len(recent_losses)
                    print(
                        f"{now_et()} {run_name} step {step_done}/{total}: "
                        f"train_loss={avg_loss:.4f} ({run_tokens / dt:,.0f} tok/s/run, {dt:.0f}s)",
                        flush=True,
                    )
                    await log_run_metric(
                        {"train/loss": avg_loss}, step=step_done
                    )
                return step_loss

            async def eval_checkpoint_inline(step_num: int, tc: Any) -> None:
                nonlocal early_stopped, early_stop_step, last_state_path, last_state_step
                if step_num in val_scores:
                    return
                metrics, preds, secs = await score_client_with_retry(
                    tc,
                    split=val_split,
                    class_weights=cw,
                    label=f"{run_name} step {step_num} val",
                    state_path=checkpoint_paths.get(step_num),
                    base_model=settings["model"],
                )
                stats["score_tokens"] += val_split.total_tokens
                stats["score_seconds"] += secs
                val_scores[step_num] = metrics
                p = pred_dir / f"val-step-{step_num}.jsonl"
                write_predictions(p, preds)
                val_pred_paths[step_num] = p
                if cluster_vol is not None:
                    try:
                        await cluster_vol.put.aio(
                            f"predictions/{run_name}/val-step-{step_num}.jsonl",
                            p.read_bytes(),
                        )
                        await cluster_vol.put.aio(
                            f"predictions/{run_name}/val-step-{step_num}.metrics.json",
                            (json.dumps(metrics) + "\n").encode(),
                        )
                    except Exception as exc:
                        print(
                            f"{now_et()} warning: failed to persist val predictions for {run_name} step {step_num}: {exc}",
                            flush=True,
                        )
                print(
                    f"{now_et()} {run_name} step {step_num}/{total}: "
                    f"val AUC {metrics.get('auc', float('nan')):.4f} "
                    f"acc {metrics.get('accuracy', float('nan')):.4f} "
                    f"nll {metrics.get('nll', float('nan')):.4f} "
                    f"({secs:.1f}s, {val_split.total_tokens / max(secs, 1e-6):,.0f} tok/s)",
                    flush=True,
                )
                if "auc" in metrics:
                    aucs = step_val_aucs.setdefault(step_num, {})
                    aucs[run_name] = float(metrics["auc"])
                    nlls = step_val_nlls.setdefault(step_num, {})
                    nlls[run_name] = float(metrics.get("nll", 0.0))
                    if len(aucs) == len(found):
                        await log_run_metric(
                            {
                                "eval/val_auc_mean": sum(aucs.values())
                                / len(aucs),
                                "eval/val_auc_best": max(aucs.values()),
                                "eval/val_auc_min": min(aucs.values()),
                                "eval/val_nll_mean": sum(nlls.values())
                                / len(nlls),
                            },
                            step=step_num,
                        )
                if (
                    early_stop_nll_pct > 0.0
                    and not early_stopped
                    and len(val_scores) >= 4
                ):
                    ema: float | None = None
                    best_ema = float("inf")
                    alpha = float(early_stop_ema_alpha)
                    for s_num in sorted(val_scores):
                        nll_val = val_scores[s_num].get("nll")
                        if nll_val is None or not math.isfinite(nll_val):
                            continue
                        ema = (
                            float(nll_val)
                            if ema is None
                            else alpha * float(nll_val) + (1.0 - alpha) * ema
                        )
                        if ema < best_ema:
                            best_ema = ema
                        elif ema > best_ema * (1.0 + early_stop_nll_pct):
                            early_stopped = True
                            early_stop_step = s_num
                            print(
                                f"{now_et()} {run_name} early-stopping at eval step {s_num}: "
                                f"EMA(a={alpha}) val_nll={ema:.4f} > best {best_ema:.4f} * {1.0 + early_stop_nll_pct:.2f}",
                                flush=True,
                            )
                            break

                # Save resumable weights whenever this checkpoint enters top-`test_top`,
                # is the final/early-stopped step, or hits the crash-recovery interval.
                if select_by == "nll":
                    ranked_so_far = sorted(
                        val_scores,
                        key=lambda s: (
                            val_scores[s].get("nll", float("inf")),
                            -val_scores[s].get("auc", -1.0),
                            s,
                        ),
                    )
                else:
                    ranked_so_far = sorted(
                        val_scores,
                        key=lambda s: (val_scores[s].get("auc", -1.0), s),
                        reverse=True,
                    )
                need_save = (
                    step_num in ranked_so_far[:test_top]
                    or step_num == total
                    or early_stopped
                    or (state_every > 0 and step_num - last_state_step >= state_every)
                )
                if need_save and step_num not in checkpoint_paths:
                    saved_state = await tc.save_state(
                        f"{run_name}-ckpt-{step_num}"
                    )
                    checkpoint_paths[step_num] = saved_state.path
                    last_state_path = saved_state.path
                    last_state_step = step_num

            step_chunk = max(1, chunk_size or batch_size)
            step_idx = 0
            if resume_checkpoints and run_name in resume_checkpoints:
                prior_ckpts = resume_checkpoints[run_name]
                if prior_ckpts:
                    checkpoint_paths.update(prior_ckpts)
                    for m_path in sorted(pred_dir.glob("val-step-*.metrics.json")):
                        stem = m_path.name.removesuffix(".metrics.json")
                        try:
                            s_num = int(stem.removeprefix("val-step-"))
                        except ValueError:
                            continue
                        p_path = pred_dir / f"val-step-{s_num}.jsonl"
                        if p_path.exists():
                            val_scores[s_num] = json.loads(m_path.read_text())
                            val_pred_paths[s_num] = p_path
                    resume_step = max(prior_ckpts)
                    last_state_step = resume_step
                    last_state_path = prior_ckpts[resume_step]
                    step_idx = total if eval_only else resume_step
                    last_log_step = step_idx
                    print(
                        f"{now_et()} {run_name}: {'eval-only' if eval_only else f'resuming from step {resume_step}/{total}'} "
                        f"({last_state_path}, {len(prior_ckpts)} prior checkpoints, "
                        f"{len(val_scores)} cached val evals)",
                        flush=True,
                    )
            recoveries = 0
            while step_idx < total and not early_stopped:
                gen = service_gen
                try:
                    if client is None:
                        if last_state_path is not None:
                            client = await service.create_training_client_from_state_with_optimizer(
                                last_state_path, base_model=settings["model"]
                            )
                        else:
                            client = await service.create_lora_training_client(
                                settings["model"],
                                rank=rank,
                                seed=seed,
                                train_mlp=True,
                                train_attn=True,
                                user_metadata=lora_meta,
                            )
                    while step_idx < total and not early_stopped:
                        epoch, batch_indices = all_batches[step_idx]
                        step_num = step_idx + 1
                        size = len(batch_indices)
                        datums = []
                        for row_idx in batch_indices.tolist():
                            ids, opt_ids, wanted, row_weight = training_item(
                                train_rows[row_idx],
                                train_split.token_ids[row_idx]
                                if train_split is not None
                                else None,
                                tokenizer,
                                option_letters,
                                cw,
                            )
                            run_tokens += len(ids)
                            run_examples += 1
                            datums.append(
                                make_training_datum(
                                    ids, opt_ids, wanted, row_weight / size
                                )
                            )

                        fb_futs = [
                            client.forward_backward_custom(
                                datums[start : start + step_chunk], loss_handle
                            )
                            for start in range(0, len(datums), step_chunk)
                        ]
                        lr = base_lr * lr_schedule_factor(
                            step_idx, total, warmup, schedule_kind
                        )
                        opt_fut = client.optim_step(
                            types.AdamParams(
                                learning_rate=lr,
                                beta1=0.9,
                                beta2=0.999,
                                eps=1e-8,
                                weight_decay=weight_decay,
                                grad_clip_norm=1.0,
                            )
                        )
                        pending.append((step_num, fb_futs, opt_fut))

                        if len(pending) >= in_flight:
                            await drain_one()

                        if step_num % every == 0 or step_num == total:
                            while pending:
                                await drain_one()
                            await eval_checkpoint_inline(step_num, client)
                        elif (
                            state_every > 0
                            and step_num - last_state_step >= state_every
                        ):
                            while pending:
                                await drain_one()
                            saved_state = await client.save_state(
                                f"{run_name}-ckpt-{step_num}"
                            )
                            last_state_path = saved_state.path
                            last_state_step = step_num
                        if step_num - last_state_step >= 50 and recoveries > 0:
                            recoveries = 0
                        step_idx += 1

                    while pending:
                        await drain_one()
                except Exception as error:
                    if not _is_transient(error):
                        raise
                    while pending:
                        _, stale_fbs, stale_opt = pending.popleft()
                        for fut in (*stale_fbs, stale_opt):
                            with contextlib.suppress(Exception):
                                await fut
                    client = None
                    recoveries += 1
                    if recoveries > 20:
                        raise
                    print(
                        f"{now_et()} {run_name} trainer interrupted near step {step_idx + 1} ({error}); "
                        f"resuming from {last_state_path or 'step 0'} (attempt {recoveries}/20)...",
                        flush=True,
                    )
                    step_idx = last_state_step
                    last_log_step = last_state_step
                    await asyncio.sleep(15)
                    err_low = str(error).lower()
                    if any(
                        tok in err_low
                        for tok in (
                            "no session",
                            "another server",
                            "holder is closed",
                            "no training client",
                        )
                    ) or isinstance(error, (tinker.APIError, ValueError)):
                        await reset_service(gen, str(error)[:120])

            train_elapsed = time.perf_counter() - run_train_start
            stats["train_tokens"] += run_tokens
            stats["train_examples"] += run_examples
            stats["train_updates"] += step_idx

            if eval_tasks:
                await asyncio.gather(*eval_tasks)

            async def load_eval_client(step_num: int) -> Any:
                state_path = checkpoint_paths[step_num]
                need_reset_gen: int | None = None
                reset_reason = ""
                for attempt in range(1, 9):
                    gen = service_gen
                    try:
                        if need_reset_gen is not None:
                            await reset_service(need_reset_gen, reset_reason)
                            need_reset_gen = None
                        return await service.create_training_client_from_state(
                            state_path,
                            base_model=settings["model"],
                        )
                    except Exception as error:
                        if not _is_transient(error) or attempt == 8:
                            raise
                        print(
                            f"{now_et()} {run_name} step {step_num} load_state interrupted ({error}); "
                            f"retrying ({attempt}/8)...",
                            flush=True,
                        )
                        if "no session" in str(error).lower() or isinstance(
                            error, (tinker.APIError, ValueError)
                        ):
                            need_reset_gen = gen
                            reset_reason = str(error)[:120]
                        await asyncio.sleep(15)
                raise AssertionError("unreachable")

            # Backfill val scores/predictions for any resumed checkpoints saved prior to restart.
            missing_val = [
                s for s in sorted(checkpoint_paths) if s not in val_scores
            ]
            for step_num in missing_val:
                client = await load_eval_client(step_num)
                await eval_checkpoint_inline(step_num, client)

            if select_by == "nll":
                ranked_steps = sorted(
                    val_scores,
                    key=lambda s: (
                        val_scores[s].get("nll", float("inf")),
                        -val_scores[s].get("auc", -1.0),
                        s,
                    ),
                )
            else:
                ranked_steps = sorted(
                    val_scores,
                    key=lambda s: (val_scores[s].get("auc", -1.0), s),
                    reverse=True,
                )
            best_step = ranked_steps[0] if ranked_steps else None
            last_step = max(val_scores) if val_scores else None

            # Score top `test_top` checkpoints + last on test using batched forward_only.
            # Score `last_step` first while its weights are still hot on `client`.
            test_scores: dict[int, dict[str, float]] = {}
            test_pred_paths: dict[int, Path] = {}
            if test_split is not None and ranked_steps:
                to_test = list(
                    dict.fromkeys(
                        [
                            *([last_step] if last_step is not None else []),
                            *ranked_steps[:test_top],
                        ]
                    )
                )
                for step_num in to_test:
                    if step_num == last_step and client is not None and not missing_val:
                        eval_tc = client
                    else:
                        client = await load_eval_client(step_num)
                        eval_tc = client
                    metrics, preds, secs = await score_client_with_retry(
                        eval_tc,
                        split=test_split,
                        class_weights=cw,
                        label=f"{run_name} step {step_num} test",
                        state_path=checkpoint_paths.get(step_num),
                        base_model=settings["model"],
                    )
                    stats["score_tokens"] += test_split.total_tokens
                    stats["score_seconds"] += secs
                    test_scores[step_num] = metrics
                    p = pred_dir / f"test-step-{step_num}.jsonl"
                    write_predictions(p, preds)
                    test_pred_paths[step_num] = p
                    print(
                        f"{now_et()} {run_name} step {step_num} TEST: "
                        f"AUC {metrics.get('auc', float('nan')):.4f} "
                        f"acc {metrics.get('accuracy', float('nan')):.4f} "
                        f"({secs:.1f}s, {test_split.total_tokens / max(secs, 1e-6):,.0f} tok/s)",
                        flush=True,
                    )

            summary = {
                "run": run_name,
                "chosen": chosen,
                "model": settings["model"],
                "updates": total,
                "train_tokens": run_tokens,
                "train_examples": run_examples,
                "train_seconds": train_elapsed,
                "best_step": best_step,
                "last_step": last_step,
                "val_scores": val_scores,
                "test_scores": test_scores,
                "val_pred_paths": val_pred_paths,
                "test_pred_paths": test_pred_paths,
                "untrained": untrained[(settings["model"], cw_setting)],
            }
            (run_dir / "summary.json").write_text(
                json.dumps(
                    {
                        k: (
                            {str(s): str(p) for s, p in v.items()}
                            if k.endswith("_paths")
                            else v
                        )
                        for k, v in summary.items()
                    },
                    indent=1,
                )
                + "\n"
            )
            return summary

        per_run = await asyncio.gather(
            *(
                run_one(i, name, chosen, settings)
                for i, (name, chosen, settings) in enumerate(found)
            )
        )
        wall_elapsed = time.perf_counter() - wall_start
    finally:
        service.holder.close()

    run_outputs = {r["run"]: r for r in per_run}
    compute_local_ensemble(sweep_cfg, found, run_outputs, val_rows, test_rows, out_dir)

    # Write results.csv in sweep.py's format + benchmark_stats.json.
    total_gpu_hours = (wall_elapsed / 3600.0) * gpu_count_for_cost

    rows_out = []
    for run_name, chosen, _ in found:
        r = run_outputs[run_name]
        best, last = r["best_step"], r["last_step"]
        best_val = r["val_scores"].get(best, {}) if best is not None else {}
        best_test = r["test_scores"].get(best, {}) if best is not None else {}
        last_test = r["test_scores"].get(last, {}) if last is not None else {}
        test_auc = best_test.get("auc")
        rows_out.append(
            {"run": run_name}
            | chosen
            | {
                "stage": "done",
                "val_auc": best_val.get("auc"),
                "val_acc": best_val.get("accuracy"),
                "best_step": best,
                "test_auc": test_auc,
                "test_acc": best_test.get("accuracy"),
                "last_test_auc": last_test.get("auc"),
                "untrained_val": r["untrained"]["validation"].get("auc"),
            }
        )
    rows_out.sort(key=lambda entry: -(entry.get("val_auc") or 0.0))

    keys = ["run", *(found[0][1] if found else []), "stage", "val_auc", "val_acc", "best_step", "test_auc", "test_acc",
            "last_test_auc", "untrained_val"]  # fmt: skip
    csv_path = out_dir / "results.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows_out)

    perf = {
        "sweep": sweep_cfg["name"],
        "runs": len(found),
        "gpu_type": gpu_type,
        "gpus": gpu_count_for_cost,
        "wall_seconds": round(wall_elapsed, 2),
        "gpu_hours": round(total_gpu_hours, 3),
        "train_tokens": stats["train_tokens"],
        "train_examples": stats["train_examples"],
        "train_updates": stats["train_updates"],
        "score_tokens": stats["score_tokens"],
        "effective_total_tok_per_s": round(
            (stats["train_tokens"] + stats["score_tokens"])
            / max(wall_elapsed, 1e-6),
            1,
        ),
        "train_tok_per_s_aggregate": round(
            stats["train_tokens"] / max(wall_elapsed, 1e-6), 1
        ),
    }
    (out_dir / "cluster_perf.json").write_text(
        json.dumps(perf, indent=1) + "\n"
    )
    return {"runs": rows_out, "perf": perf, "csv": str(csv_path)}


def load_dataset_from_outerproduct(
    data_vol: Any,
    data_prefix: str,
    found: list[tuple[str, dict[str, Any], dict[str, Any]]],
    revision: str | None,
    data_dir: Path,
) -> tuple[
    Any,
    list[dict[str, Any]],
    list[dict[str, Any]],
    tuple[TokenizedSplit, TokenizedSplit, TokenizedSplit | None] | None,
]:
    """The dataset at `<data_prefix>/` on `data_vol`: its pre-tokenized mmap cache for this tokenizer when there is one,
    else its JSONL splits. The last element is the pre-tokenized splits, or None."""
    from decision import download_file

    data_dir.mkdir(parents=True, exist_ok=True)
    model_name = found[0][2]["model"]
    tok_hash = tokenizer_hash_for(model_name, revision)
    loaded = load_pretokenized_splits(data_vol, data_prefix, tok_hash, data_dir / "tokens")
    if loaded is not None:
        t_sp, v_sp, te_sp = loaded
        test_rows = te_sp.rows if te_sp is not None else []
        return t_sp.rows, v_sp.rows, test_rows, (t_sp, v_sp, te_sp)

    for split_name in ("train.jsonl", "validation.jsonl", "test.jsonl"):
        key = f"{data_prefix}/{split_name}"
        try:
            download_file(data_vol, key, data_dir / split_name)
        except FileNotFoundError:
            continue
    train_rows, val_rows, test_rows = load_dataset_local(data_dir)
    return train_rows, val_rows, test_rows, None


def load_dataset_local(
    data_dir: Path,
) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]:
    from decision import read_records

    if (data_dir / "train.jsonl").stat().st_size > 1024 * 1024 * 1024:
        print(
            f"{now_et()} indexing large train.jsonl ({(data_dir / 'train.jsonl').stat().st_size / 1e9:.2f} GB) lazily...",
            flush=True,
        )
        train = IndexedJsonlRecords(data_dir / "train.jsonl")
    else:
        train = read_records(data_dir / "train.jsonl")
    val = read_records(data_dir / "validation.jsonl")
    test = (
        read_records(data_dir / "test.jsonl")
        if (data_dir / "test.jsonl").exists()
        else []
    )
    return train, val, test


def _outerproduct_auth() -> tuple[str, str]:
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    key = os.environ.get("OUTERPRODUCT_API_KEY", "").strip()
    base = (
        os.environ.get("OUTERPRODUCT_BASE_URL", "https://api.outerproduct.com")
        .strip()
        .rstrip("/")
    )
    if not key:
        sys.exit("OUTERPRODUCT_API_KEY not set in environment or .env")
    return base, key


# A driver Run reads its TrainingCluster's API key from this variable, set from a workspace Secret: Run arguments
# show on the Run dashboard.
CLUSTER_KEY_ENV = "TRAINING_CLUSTER_API_KEY"


def cluster_key_secret(client: Any, cluster_url: str, cluster_api_key: str) -> Any:
    """The workspace Secret holding a TrainingCluster's API key, one per cluster URL, set to `cluster_api_key`."""
    import hashlib

    import outerproduct as op

    value = op.SecretValue(generic=cluster_api_key.encode())
    name = f"training-cluster-{hashlib.sha256(cluster_url.encode()).hexdigest()[:16]}"
    return client.secrets.update(client.secrets.create_if_missing(name, value), value=value)


def create_training_cluster(
    *,
    name: str,
    trainer_gpu_type: str,
    sample_on_trainers: bool,
    base_model: str,
    trainer_shapes: dict[str, dict[str, int]] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[str, str, str, str]:
    """Create a TrainingCluster via Connect-RPC, wait until ready, return (uid, url, api_key, region)."""
    import httpx

    if base_url and api_key:
        base, key = base_url.rstrip("/"), api_key
    else:
        base, key = _outerproduct_auth()
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    shapes = trainer_shapes or {}
    body = {
        "name": name,
        "baseModel": base_model,
        "trainerGpuType": trainer_gpu_type,
        "samplerGpuType": trainer_gpu_type,
        "sampleOnTrainers": sample_on_trainers,
        "trainerShapes": {
            model: {
                "gpus": shape.get("gpus", 0),
                "tensor": shape.get("tensor", 0),
                "expert": shape.get("expert", 0),
            }
            for model, shape in shapes.items()
        },
        "initialTrainerConfig": base_model,
        "modelConfigs": [
            {
                "name": model,
                "baseModel": model,
                "trainerGpuType": trainer_gpu_type,
                "sampleOnTrainer": sample_on_trainers,
                "trainerGpuCount": shape.get("gpus", 0),
                "tensorParallelSize": shape.get("tensor", 0),
                "expertParallelSize": shape.get("expert", 0),
                "samplerGpuType": trainer_gpu_type,
            }
            for model, shape in {base_model: {}, **shapes}.items()
        ],
    }
    with httpx.Client(timeout=60.0) as http:
        resp = http.post(
            f"{base}/outerproduct.training_cluster.v1alpha.TrainingClusterService/CreateTrainingCluster",
            headers=headers,
            json=body,
        )
        resp.raise_for_status()
        op = resp.json()
        op_uid = op["uid"]
        meta_uid = (op.get("metadata") or {}).get("uid", "")
        print(
            f"{now_et()} waiting on operation {op_uid} (cluster {meta_uid or name})...",
            flush=True,
        )
        while not op.get("done"):
            wait = http.post(
                f"{base}/outerproduct.operation.v1alpha.OperationService/WaitOperation",
                headers=headers,
                json={"operation": op_uid, "timeout": "30s"},
                timeout=45.0,
            )
            wait.raise_for_status()
            op = wait.json()
        if op.get("error"):
            raise RuntimeError(f"CreateTrainingCluster failed: {op['error']}")
        tc = op.get("response") or {}
        uid = tc.get("uid") or meta_uid
        status = tc.get("status") or {}
        url = status.get("url")
        region = status.get("region") or ""
        tc_key = tc.get("apiKey") or tc.get("api_key")
        if not url or not tc_key:
            raise RuntimeError(
                f"CreateTrainingCluster response missing url/apiKey: {tc}"
            )
        return uid, url, tc_key, region


def delete_training_cluster(
    uid: str, *, base_url: str | None = None, api_key: str | None = None
) -> None:
    import httpx

    if base_url and api_key:
        base, key = base_url.rstrip("/"), api_key
    else:
        base, key = _outerproduct_auth()
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=30.0) as http:
        resp = http.post(
            f"{base}/outerproduct.training_cluster.v1alpha.TrainingClusterService/DeleteTrainingCluster",
            headers=headers,
            json={"trainingCluster": uid},
        )
        resp.raise_for_status()


def cmd_plan(args: argparse.Namespace) -> None:
    sweep_cfg, found = parse_sweep(args.sweep)
    cluster_cfg = sweep_cfg.get("cluster", {})
    gpu_type = cluster_cfg.get(
        "trainer_gpu_type", found[0][2].get("gpu_type", "H100")
    )
    print(
        f"cluster sweep {sweep_cfg['name']}: {len(found)} runs on {gpu_type} training cluster (sample_on_trainers=True)"
    )
    for run_name, chosen, settings in found:
        meta = build_lora_metadata(settings)
        print(
            f"  {run_name:48s}  model={settings['model']}  rank={settings['rank']}  {meta}  {chosen}"
        )


REMOTE_VOLUME = "relbench-cluster-sweeps"


def remote_sweep_driver(client: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Run the Tinker sweep client inside an OuterProduct CPU Run (never on the user's laptop)."""
    import tempfile

    from transformers import AutoTokenizer

    from decision import SUPPORTED_MODELS

    sweep_path = ROOT / payload["sweep_rel"]
    sweep_cfg, found = parse_sweep(sweep_path)
    cluster_cfg = sweep_cfg.get("cluster", {})
    model_name = found[0][2]["model"]
    gpu_type = payload.get("gpu_type") or cluster_cfg.get(
        "trainer_gpu_type", found[0][2].get("gpu_type", "H100")
    )
    vol = client.volumes.from_name(payload["volume"])
    data_vol = client.volumes.from_name(
        payload.get("data_volume") or payload["volume"]
    )
    data_prefix = payload["data_prefix"]
    run_uid = getattr(client, "run_uid", None) or f"run-{int(time.time())}"
    result_prefix = f"results/{sweep_cfg['name']}/{run_uid}"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        revision = SUPPORTED_MODELS.get(model_name)
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=revision
        )
        train_rows, val_rows, test_rows, pretokenized = load_dataset_from_outerproduct(
            data_vol, data_prefix, found, revision, tmp_path / "data"
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        created_cluster = payload.get("created_cluster")
        cluster_url = payload.get("cluster_url") or cluster_cfg.get("url")
        cluster_api_key = os.environ.get(CLUSTER_KEY_ENV) or cluster_cfg.get(
            "api_key"
        )
        base_url = getattr(client, "base_url", None)
        api_key = getattr(client, "_api_key", None)
        if not cluster_url or not cluster_api_key:
            shapes = dict(cluster_cfg.get("trainer_shapes") or {})
            if payload.get("trainer_gpus"):
                shapes[model_name] = {"gpus": int(payload["trainer_gpus"])}
            print(
                f"{now_et()} creating OuterProduct TrainingCluster ({gpu_type}, sample_on_trainers=True, base_model={model_name}, shapes={shapes or 'auto'})...",
                flush=True,
            )
            created_cluster, cluster_url, cluster_api_key, cluster_region = (
                create_training_cluster(
                    name=f"relbench-{sweep_cfg['name']}-{int(time.time()) % 10000}"[
                        :48
                    ].rstrip("-"),
                    trainer_gpu_type=gpu_type,
                    sample_on_trainers=True,
                    base_model=model_name,
                    trainer_shapes=shapes or None,
                    base_url=base_url,
                    api_key=api_key,
                )
            )
            print(
                f"{now_et()} cluster {created_cluster} ready at {cluster_url} (region={cluster_region or 'unknown'})",
                flush=True,
            )

        gateway = os.environ.get("OUTERPRODUCT_GATEWAY", "").strip()
        if gateway and cluster_url and cluster_url.startswith("https://"):
            from urllib.parse import urlsplit

            parsed_cluster = urlsplit(cluster_url)
            if parsed_cluster.hostname:
                cluster_url = (
                    f"http://{gateway}:5052/_route/{parsed_cluster.hostname}"
                    f"{parsed_cluster.path}"
                ).rstrip("/")
                print(
                    f"{now_et()} routing Tinker client via direct peer relay ({cluster_url})",
                    flush=True,
                )

        resume_checkpoints: dict[str, dict[int, str]] | None = None
        resume_prefix = (payload.get("resume_prefix") or "").strip("/")
        resume_volume = (payload.get("resume_volume") or "").strip()
        resume_steps = {
            int(s)
            for s in (payload.get("resume_steps") or [])
        }
        cluster_vol: Any = None
        try:
            if created_cluster:
                cl_info = client.training_clusters.get(created_cluster)
                cluster_vol = client.volumes.get(cl_info.volume)
            if (resume_prefix or resume_volume) and cluster_vol is not None:
                import re

                dst_vol = cluster_vol
                src_vol = (
                    client.volumes.get(resume_volume)
                    if resume_volume
                    else vol
                )
                src_label = resume_volume or resume_prefix

                async def _restore_checkpoints() -> dict[str, dict[int, str]]:
                    src_root = (
                        "checkpoints/"
                        if resume_volume
                        else f"{resume_prefix}/checkpoints/"
                    )
                    step_re = re.compile(r"-ckpt-(\d+)/")
                    keys: list[str] = []
                    async for batch in src_vol.list(src_root):
                        for item in batch:
                            p = item["path"]
                            if resume_steps:
                                ms = step_re.search(p)
                                if ms and int(ms.group(1)) not in resume_steps:
                                    continue
                            keys.append(p)
                    pred_root = (
                        "predictions/"
                        if resume_volume
                        else f"{resume_prefix}/predictions/"
                    )
                    pred_step_re = re.compile(r"/val-step-(\d+)\.(?:jsonl|metrics\.json)$")
                    pred_keys: list[str] = []
                    with contextlib.suppress(Exception):
                        async for batch in src_vol.list(pred_root):
                            for item in batch:
                                p = item["path"]
                                mp = pred_step_re.search(p)
                                if not mp:
                                    continue
                                if resume_steps and int(mp.group(1)) not in resume_steps:
                                    continue
                                if not payload.get("rescore_val"):
                                    pred_keys.append(p)

                    sem = asyncio.Semaphore(8)
                    restored: dict[str, dict[int, str]] = {}
                    ckpt_re = re.compile(
                        r"^checkpoints/([^/]+)/weights/(.+)-ckpt-(\d+)/meta\.json$"
                    )
                    pred_rel_re = re.compile(r"^predictions/([^/]+)/(val-step-\d+\.(?:jsonl|metrics\.json))$")

                    async def _copy_one(src_key: str) -> None:
                        rel_key = (
                            src_key
                            if resume_volume
                            else src_key[len(resume_prefix) + 1 :]
                        )
                        async with sem:
                            for attempt in range(1, 5):
                                try:
                                    result = await src_vol.get.aio(src_key)
                                    data = bytes(await result.bytes_async())
                                    await dst_vol.put.aio(rel_key, data)
                                    break
                                except Exception as exc:
                                    if attempt == 4:
                                        raise
                                    print(
                                        f"{now_et()} retrying checkpoint copy {rel_key} ({attempt}/4): {exc}",
                                        flush=True,
                                    )
                                    await asyncio.sleep(3.0 * attempt)
                        m = ckpt_re.match(rel_key)
                        if m:
                            model_id, rname, step_s = m.group(1), m.group(2), m.group(3)
                            restored.setdefault(rname, {})[int(step_s)] = (
                                f"tinker://{model_id}/weights/{rname}-ckpt-{step_s}"
                            )
                        mp = pred_rel_re.match(rel_key)
                        if mp:
                            rname, fname = mp.group(1), mp.group(2)
                            local_pred = out_dir / "cluster" / rname / "predictions" / fname
                            local_pred.parent.mkdir(parents=True, exist_ok=True)
                            local_pred.write_bytes(data)

                    await asyncio.gather(*[_copy_one(k) for k in (*keys, *pred_keys)])
                    print(
                        f"{now_et()} restored {len(keys)} checkpoint files and {len(pred_keys)} cached val files "
                        f"from {src_label} into {cl_info.volume} ({len(restored)} runs)",
                        flush=True,
                    )
                    return restored

                resume_checkpoints = asyncio.run(_restore_checkpoints())

            out = asyncio.run(
                run_sweep_async(
                    sweep_cfg,
                    found,
                    cluster_url=cluster_url,
                    cluster_api_key=cluster_api_key,
                    train_rows=train_rows,
                    val_rows=val_rows,
                    test_rows=test_rows,
                    tokenizer=tokenizer,
                    out_dir=out_dir,
                    in_flight=int(payload["in_flight"]),
                    chunk_size=int(payload["chunk_size"]),
                    eval_concurrency=int(payload["eval_concurrency"]),
                    eval_batch_size=int(payload.get("eval_batch_size", 64)),
                    eval_in_flight=int(payload.get("eval_in_flight", 16)),
                    stagger_seconds=float(payload["stagger_seconds"]),
                    gpu_count_for_cost=int(
                        payload.get("trainer_gpus") or payload.get("gpus") or 1
                    ),
                    gpu_type=gpu_type,
                    max_updates=payload.get("max_updates"),
                    state_every=int(payload.get("state_every", 300)),
                    early_stop_nll_pct=float(
                        payload.get("early_stop_nll_pct", 0.0)
                    ),
                    early_stop_ema_alpha=float(
                        payload.get("early_stop_ema_alpha", 0.3)
                    ),
                    op_client=client,
                    cluster_vol=cluster_vol,
                    pretokenized=pretokenized,
                    resume_checkpoints=resume_checkpoints,
                    eval_only=bool(payload.get("eval_only", False)),
                    select_by=str(payload.get("select_by", "auc")),
                )
            )
            uploaded: list[str] = []
            for file_path in sorted(out_dir.rglob("*")):
                if not file_path.is_file():
                    continue
                if file_path.parent.name == "predictions" and not file_path.name.startswith("test-step-"):
                    continue
                rel = str(file_path.relative_to(out_dir))
                vol.put(f"{result_prefix}/{rel}", file_path)
                uploaded.append(f"{result_prefix}/{rel}")
            ensembles = {
                p.name: json.loads(p.read_text())
                for p in sorted(out_dir.glob("ensemble-*.json"))
            }
            print("\nCluster performance:", json.dumps(out["perf"], indent=2))
            for ens_name, ens in ensembles.items():
                print(f"{ens_name}: equal-weight", json.dumps(ens["equal"]))
            return {
                "cluster": created_cluster,
                "result_prefix": result_prefix,
                "uploaded": uploaded,
                "perf": out["perf"],
                "ensembles": ensembles,
                "csv": (out_dir / "results.csv").read_text()
                if (out_dir / "results.csv").exists()
                else "",
            }
        finally:
            if created_cluster is not None and not payload.get("keep_cluster"):
                print(
                    f"{now_et()} deleting temporary cluster {created_cluster}...",
                    flush=True,
                )
                delete_training_cluster(
                    created_cluster, base_url=base_url, api_key=api_key
                )


def _driver_image(sweep_path: Path) -> Any:
    """The driver's image: its packages, and only the repository files it reads, at /app (never .env or .local)."""
    import outerproduct as op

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
    )
    for name in (
        "cluster_sweep.py",
        "decision.py",
        "sweep.py",
        "config/base.toml",
    ):
        img = img.add_local_file(str(ROOT / name), f"/app/{name}")
    rel_sweep = sweep_path.resolve().relative_to(ROOT.resolve())
    return img.add_local_file(str(sweep_path.resolve()), f"/app/{rel_sweep}")


def _submit_driver_run(
    client: Any,
    *,
    fn: Any,
    args: tuple[Any, ...],
    image: Any,
    name: str,
    cpu: int,
    memory_bytes: int,
    timeout: int,
    region: str | None,
    env_vars: dict[str, Any],
    base_url: str,
    api_key: str,
) -> Any:
    """Submit a remote driver Run, pinning `region` via SDK or Connect-RPC fallback. `env_vars` maps names to
    Secrets."""
    import base64
    import inspect

    import outerproduct as op

    if not region or "region" in inspect.signature(client.run.aio).parameters:
        kwargs: dict[str, Any] = {}
        if region:
            kwargs["region"] = region
        return client.run(
            fn=fn,
            args=args,
            image=image,
            name=name,
            cpu=cpu,
            memory_bytes=memory_bytes,
            timeout=timeout,
            env_vars=env_vars,
            retry_strategy=op.RetryStrategy(max_attempts=1),
            **kwargs,
        )

    import cloudpickle
    import httpx
    from outerproduct import _display, _files

    async def publish_and_build() -> tuple[str, str, list[str], dict[str, str], dict[str, dict[str, str]]]:
        native = client._client
        function, source_name, source, images = _files.function(fn)
        prepared = [*images.values(), image]
        await asyncio.gather(
            _files.publish_images(native, prepared),
            op._build_images(native, prepared),
        )
        source_mounts: dict[str, str] = {}
        if source is not None:
            [source_mount] = await _files.publish(native, [[source]])
            source_mounts[source_name] = source_mount
        image_uid = await op._build_image(native, image)
        file_mounts = [*source_mounts.values(), *filter(None, [image._file_mount])]
        objects = {
            key: {"image": value._image, "fileMount": value._file_mount or ""}
            for key, value in images.items()
        }
        return function, image_uid, file_mounts, source_mounts, objects

    function, image_uid, file_mounts, source_mounts, objects = asyncio.run(
        publish_and_build()
    )
    summary = _display.summarize(fn, args, {})
    body = {
        "run": {
            "name": name,
            "spec": {
                "call": {
                    "function": function,
                    "arguments": base64.b64encode(
                        cloudpickle.dumps((tuple(args), {}))
                    ).decode("ascii"),
                    "image": image_uid,
                    "fileMounts": file_mounts,
                    "sourceFileMounts": source_mounts,
                    "computeSpec": {
                        "cpus": cpu,
                        "memoryBytes": str(memory_bytes),
                        "region": region,
                    },
                    "envVars": {
                        key: {"secret": {"secret": secret.uid}}
                        for key, secret in env_vars.items()
                    },
                    "retryStrategy": {"maxAttempts": 1},
                    "summary": {
                        "name": summary.name,
                        "source": summary.source,
                        "arguments": [
                            {"name": a.name, "value": a.value}
                            for a in summary.arguments
                        ],
                    },
                    "name": name,
                    "timeout": f"{int(timeout)}s",
                },
                "objects": objects,
            },
        }
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=60.0) as http:
        resp = http.post(
            f"{base_url.rstrip('/')}/outerproduct.run.v1alpha.RunService/CreateRun",
            headers=headers,
            json=body,
        )
        resp.raise_for_status()
        run_uid = resp.json()["uid"]
    return client.get_run(run_uid)


def submit_remote_sweep(args: argparse.Namespace) -> None:
    """Upload dataset if needed, start the TrainingCluster, and launch remote_sweep_driver in its region."""
    import importlib

    import outerproduct as op

    base_url, api_key = _outerproduct_auth()
    client = op.OuterProductClient(api_key=api_key, base_url=base_url)
    vol = client.volumes.create_if_missing(args.volume)
    sweep_path = Path(args.sweep).resolve()
    sweep_cfg, found = parse_sweep(sweep_path)
    cluster_cfg = sweep_cfg.get("cluster", {})
    model_name = found[0][2]["model"]
    gpu_type = args.gpu_type or cluster_cfg.get(
        "trainer_gpu_type", found[0][2].get("gpu_type", "H100")
    )
    data_volume = args.data_volume or args.volume
    if args.data_prefix:
        data_prefix = args.data_prefix.strip("/")
    else:
        if not args.data_dir:
            sys.exit(
                "--remote requires either --data-prefix (for existing Volume data) or --data-dir"
            )
        data_dir = Path(args.data_dir).resolve()
        data_prefix = f"datasets/{data_dir.name}"

        async def ensure_uploaded() -> None:
            existing = {
                m["path"]
                async for batch in vol.list(f"{data_prefix}/")
                for m in batch
            }
            for name in (
                "train.jsonl",
                "validation.jsonl",
                "test.jsonl",
            ):
                local_file = data_dir / name
                key = f"{data_prefix}/{name}"
                if local_file.exists() and key not in existing:
                    print(
                        f"{now_et()} uploading {local_file.name} ({local_file.stat().st_size / 1e6:.1f} MB) to {args.volume}/{key}...",
                        flush=True,
                    )
                    await vol.put.aio(key, local_file)

        asyncio.run(ensure_uploaded())

    created_cluster: str | None = args.cluster_uid
    cluster_url = args.cluster_url or cluster_cfg.get("url")
    cluster_api_key = args.cluster_api_key or cluster_cfg.get("api_key")
    driver_region = args.region or ""
    if not cluster_url or not cluster_api_key:
        shapes = dict(cluster_cfg.get("trainer_shapes") or {})
        if args.trainer_gpus:
            shapes[model_name] = {"gpus": int(args.trainer_gpus)}
        print(
            f"{now_et()} creating OuterProduct TrainingCluster ({gpu_type}, sample_on_trainers=True, base_model={model_name}, shapes={shapes or 'auto'})...",
            flush=True,
        )
        created_cluster, cluster_url, cluster_api_key, cluster_region = (
            create_training_cluster(
                name=f"relbench-{sweep_cfg['name']}-{int(time.time()) % 10000}"[
                    :48
                ].rstrip("-"),
                trainer_gpu_type=gpu_type,
                sample_on_trainers=True,
                base_model=model_name,
                trainer_shapes=shapes or None,
                base_url=base_url,
                api_key=api_key,
            )
        )
        if not driver_region:
            driver_region = cluster_region
        print(
            f"{now_et()} cluster {created_cluster} ready at {cluster_url} (region={cluster_region or 'unknown'})",
            flush=True,
        )

    mod = importlib.import_module("cluster_sweep")
    payload = {
        "sweep_rel": str(sweep_path.relative_to(ROOT.resolve())),
        "volume": args.volume,
        "data_volume": data_volume,
        "data_prefix": data_prefix,
        "created_cluster": created_cluster,
        "cluster_url": cluster_url,
        "gpu_type": gpu_type,
        "gpus": args.gpus,
        "trainer_gpus": args.trainer_gpus,
        "keep_cluster": args.keep_cluster,
        "in_flight": args.in_flight,
        "chunk_size": args.chunk_size,
        "eval_concurrency": args.eval_concurrency,
        "eval_batch_size": args.eval_batch_size,
        "eval_in_flight": args.eval_in_flight,
        "stagger_seconds": args.stagger_seconds,
        "max_updates": args.max_updates,
        "state_every": args.state_every,
        "early_stop_nll_pct": args.early_stop_nll_pct,
        "early_stop_ema_alpha": args.early_stop_ema_alpha,
        "resume_prefix": args.resume_prefix,
        "resume_volume": args.resume_volume,
        "resume_steps": [
            int(s.strip())
            for s in (args.resume_steps or "").split(",")
            if s.strip()
        ],
        "eval_only": bool(args.eval_only),
        "rescore_val": bool(args.rescore_val),
        "select_by": args.select_by,
    }
    run_name = f"relbench-{sweep_cfg['name']}-driver"[:60].rstrip("-")
    driver_cpu = int(args.driver_cpu)
    driver_mem = int(args.driver_memory_gib)
    driver_timeout = int(args.driver_timeout_hours * 3600)
    print(
        f"{now_et()} submitting remote Tinker driver Run {run_name} ({driver_cpu} CPU / {driver_mem} GiB / {args.driver_timeout_hours}h, region={driver_region or 'any'})...",
        flush=True,
    )
    try:
        handle = _submit_driver_run(
            client,
            fn=mod.remote_sweep_driver,
            args=(payload,),
            image=_driver_image(sweep_path),
            name=run_name,
            cpu=driver_cpu,
            memory_bytes=driver_mem << 30,
            timeout=driver_timeout,
            region=driver_region or None,
            env_vars={CLUSTER_KEY_ENV: cluster_key_secret(client, cluster_url, cluster_api_key)},
            base_url=base_url,
            api_key=api_key,
        )
    except Exception:
        if created_cluster is not None and not args.keep_cluster:
            print(
                f"{now_et()} driver submission failed; deleting temporary cluster {created_cluster}...",
                flush=True,
            )
            delete_training_cluster(
                created_cluster, base_url=base_url, api_key=api_key
            )
        raise
    print(f"{now_et()} submitted driver Run {handle.uid}", flush=True)
    if args.detach:
        return
    result = handle.wait()
    out_dir = legacy_sweep.OUT / sweep_cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if result.get("csv"):
        (out_dir / "results.csv").write_text(result["csv"])
    if result.get("perf"):
        (out_dir / "cluster_perf.json").write_text(
            json.dumps(result["perf"], indent=2) + "\n"
        )
    for ens_name, ens in (result.get("ensembles") or {}).items():
        (out_dir / ens_name).write_text(json.dumps(ens, indent=1) + "\n")
    print(json.dumps(result.get("perf", {}), indent=2))


def cmd_run(args: argparse.Namespace) -> None:
    if args.remote and not args.dry_run:
        submit_remote_sweep(args)
        return
    if not args.dry_run and (args.resume_prefix or args.resume_volume or args.eval_only):
        sys.exit("--resume-prefix, --resume-volume and --eval-only need --remote")
    import outerproduct as op
    from transformers import AutoTokenizer

    from decision import SUPPORTED_MODELS

    sweep_cfg, found = parse_sweep(args.sweep)
    cluster_cfg = sweep_cfg.get("cluster", {})
    out_dir = legacy_sweep.OUT / sweep_cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name = found[0][2]["model"]
    gpu_type = args.gpu_type or cluster_cfg.get(
        "trainer_gpu_type", found[0][2].get("gpu_type", "H100")
    )
    revision = SUPPORTED_MODELS.get(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)

    created_cluster = None
    cluster_url = args.cluster_url or cluster_cfg.get("url")
    cluster_api_key = args.cluster_api_key or cluster_cfg.get("api_key")

    pretokenized = None
    if args.data_dir:
        train_rows, val_rows, test_rows = load_dataset_local(Path(args.data_dir))
    elif args.data_prefix:
        base_url, api_key = _outerproduct_auth()
        client = op.OuterProductClient(api_key=api_key, base_url=base_url)
        data_vol = client.volumes.from_name(args.data_volume or args.volume)
        train_rows, val_rows, test_rows, pretokenized = load_dataset_from_outerproduct(
            data_vol, args.data_prefix.strip("/"), found, revision, out_dir / "data"
        )
    else:
        sys.exit("run needs --data-prefix (a dataset on --data-volume) or --data-dir")

    if args.dry_run:
        print(
            f"dry-run complete: {len(train_rows):,} train, {len(val_rows):,} val, {len(test_rows):,} test rows"
            f" ({'pre-tokenized' if pretokenized is not None else 'tokenized on the fly'})"
        )
        return

    if not cluster_url or not cluster_api_key:
        shapes = dict(cluster_cfg.get("trainer_shapes") or {})
        if args.trainer_gpus:
            shapes[model_name] = {"gpus": args.trainer_gpus}
        print(
            f"{now_et()} creating OuterProduct TrainingCluster ({gpu_type}, sample_on_trainers=True, base_model={model_name}, shapes={shapes or 'auto'})...",
            flush=True,
        )
        created_cluster, cluster_url, cluster_api_key, cluster_region = create_training_cluster(
            name=f"relbench-{sweep_cfg['name']}-{int(time.time()) % 10000}"[
                :48
            ].rstrip("-"),
            trainer_gpu_type=gpu_type,
            sample_on_trainers=True,
            base_model=model_name,
            trainer_shapes=shapes or None,
        )
        print(
            f"{now_et()} cluster {created_cluster} ready at {cluster_url} (region={cluster_region or 'unknown'})",
            flush=True,
        )

    try:
        out = asyncio.run(
            run_sweep_async(
                sweep_cfg,
                found,
                cluster_url=cluster_url,
                cluster_api_key=cluster_api_key,
                train_rows=train_rows,
                val_rows=val_rows,
                test_rows=test_rows,
                tokenizer=tokenizer,
                out_dir=out_dir,
                in_flight=args.in_flight,
                chunk_size=args.chunk_size,
                eval_concurrency=args.eval_concurrency,
                eval_batch_size=args.eval_batch_size,
                eval_in_flight=args.eval_in_flight,
                stagger_seconds=args.stagger_seconds,
                gpu_count_for_cost=args.trainer_gpus or args.gpus,
                gpu_type=gpu_type,
                max_updates=args.max_updates,
                state_every=args.state_every,
                early_stop_nll_pct=args.early_stop_nll_pct,
                early_stop_ema_alpha=args.early_stop_ema_alpha,
                pretokenized=pretokenized,
                select_by=args.select_by,
            )
        )
        print("\nCluster performance:", json.dumps(out["perf"], indent=2))
        print(f"Results written to {out['csv']}")
    finally:
        if created_cluster is not None and not args.keep_cluster:
            print(
                f"{now_et()} deleting temporary cluster {created_cluster}...",
                flush=True,
            )
            delete_training_cluster(created_cluster)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "command", choices=("plan", "run")
    )
    parser.add_argument("sweep", help="config/<db>__<task>/<role>.toml")
    parser.add_argument("--cluster-uid", default=None)
    parser.add_argument("--cluster-url", default=None)
    parser.add_argument("--cluster-api-key", default=None)
    parser.add_argument("--gpu-type", default=None)
    parser.add_argument(
        "--gpus",
        type=int,
        default=1,
        help="Trainer GPUs held (for GPU-hour accounting)",
    )
    parser.add_argument(
        "--trainer-gpus",
        type=int,
        default=8,
        help="Explicit GPUs per trainer in trainer_shapes (0 = auto)",
    )
    parser.add_argument("--keep-cluster", action="store_true")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Local directory of train/validation/test JSONL splits",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--in-flight", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--eval-concurrency", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--eval-in-flight", type=int, default=16)
    parser.add_argument("--stagger-seconds", type=float, default=0.0)
    parser.add_argument(
        "--max-updates",
        type=int,
        default=None,
        help="Updates per run; the learning rate decays to zero over them (a refit's length)",
    )
    parser.add_argument(
        "--state-every",
        type=int,
        default=1000,
        help="Save full resumable adapter+optimizer state every N steps (0 to disable)",
    )
    parser.add_argument(
        "--early-stop-nll-pct",
        type=float,
        default=0.0,
        help="Stop a seed when EMA of val NLL exceeds best EMA by this fraction (e.g. 0.10 = +10%%; 0 disables)",
    )
    parser.add_argument(
        "--early-stop-ema-alpha",
        type=float,
        default=0.3,
        help="Smoothing factor alpha for val NLL EMA early stopping (default 0.3)",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Run the Tinker sweep client inside an OuterProduct CPU Run (client.run) instead of locally",
    )
    parser.add_argument(
        "--detach",
        action="store_true",
        help="With --remote, print the submitted Run UID and exit without waiting",
    )
    parser.add_argument(
        "--volume",
        default=REMOTE_VOLUME,
        help="OuterProduct Volume for remote results storage",
    )
    parser.add_argument(
        "--data-volume",
        default="relbench-data",
        help="OuterProduct Volume containing pre-built datasets",
    )
    parser.add_argument(
        "--data-prefix",
        default=None,
        help="Prefix inside --data-volume containing train/validation/test JSONL splits",
    )
    parser.add_argument("--driver-cpu", type=int, default=16)
    parser.add_argument("--driver-memory-gib", type=int, default=64)
    parser.add_argument("--driver-timeout-hours", type=float, default=48.0)
    parser.add_argument(
        "--region",
        default=None,
        help="With --remote, pin the driver Run to this region (defaults to the TrainingCluster's region)",
    )
    parser.add_argument(
        "--resume-prefix",
        default=None,
        help="With --remote, copy saved checkpoints from <volume>/<prefix>/checkpoints/ into the new cluster Volume and resume each seed from its latest saved step",
    )
    parser.add_argument(
        "--resume-volume",
        default=None,
        help="With --remote, copy saved checkpoints directly from a previous cluster Volume UID (e.g. volume_...) into the new cluster Volume and resume each seed from its latest saved step",
    )
    parser.add_argument(
        "--resume-steps",
        default=None,
        help="With --resume-prefix/--resume-volume, comma-separated checkpoint steps to restore (e.g. 1600,2000,2400,2800,3200,5448)",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="With --resume-prefix/--resume-volume, skip training and only score restored checkpoints on val/test + ensemble",
    )
    parser.add_argument(
        "--rescore-val",
        action="store_true",
        help="With --resume-prefix/--resume-volume, restore checkpoints only, not their val predictions, so every restored step is scored on this --data-prefix's validation split",
    )
    parser.add_argument(
        "--select-by",
        choices=("auc", "nll"),
        default="auc",
        help="Validation metric used to rank checkpoints per seed (default auc; use nll on rare-positive / drifting splits)",
    )
    args = parser.parse_args()
    run = tomllib.loads(Path(args.sweep).read_text()).get("run", {})
    if unknown := sorted(set(run) - set(vars(args))):
        sys.exit(f"{args.sweep}: [run] has no option {unknown}")
    parser.set_defaults(**run)
    args = parser.parse_args()
    {
        "plan": cmd_plan,
        "run": cmd_run,
    }[args.command](args)


if __name__ == "__main__":
    main()
