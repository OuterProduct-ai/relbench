"""Score untrained base Qwen3.5-2B official test AUROC across RelBench tasks via a single right-sized TrainingCluster.

Uses the exact same batched `forward_only` RPC path (`score_split_forward`) and pre-tokenized mmap caches
as `cluster_sweep.py` (step-0 LoRA where B=0 => exact base model logprobs), never raw HF transformers.
The scoring runs in an OuterProduct CPU Run and writes results/base-eval-2b/<run>/results.json on
--results-volume. Needs OUTERPRODUCT_API_KEY.

The README's Base model column is this script on each entry's own test prompts: the data_prefix of every
config/<db>__<task>/refit.toml.

Usage:
    python eval_base_test.py \
      rel-amazon/item-churn-refit rel-amazon/user-churn-refit \
      rel-avito/user-clicks-refit rel-avito/user-visits-refit \
      rel-event/user-ignore-refit rel-event/user-repeat-refit \
      rel-f1/driver-dnf-refit rel-f1/driver-top3-refit \
      rel-hm/user-churn-refit \
      rel-stack/user-badge-refit rel-stack/user-engagement-refit \
      rel-trial/study-outcome-refit \
      --trainer-gpus 2 --detach
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = "Qwen/Qwen3.5-2B"
DEFAULT_DATA_VOLUME = "relbench-data"
DEFAULT_RESULTS_VOLUME = "relbench-cluster-sweeps"


def _load_test_split(
    data_vol: Any,
    prefix: str,
    tok_hash: str,
    tokenizer: Any,
    option_letters: list[int],
    work_dir: Path,
) -> tuple[Any, bool]:
    """Load only the `test` split from pre-tokenized mmap cache if present, else `test.jsonl`."""
    import cluster_sweep as cs
    from decision import download_file

    tok_prefix = f"{prefix}/tokens-{tok_hash}"
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        manifest = json.loads(
            bytes(data_vol.get(f"{tok_prefix}/manifest.json").bytes())
        )
    except FileNotFoundError:
        manifest = None

    if manifest and "test" in manifest.get("splits", {}):
        tok_p = work_dir / "test.tokens.u32"
        off_p = work_dir / "test.offsets.i64"
        meta_p = work_dir / "test.meta.jsonl"
        for suffix, dst in (
            (".tokens.u32", tok_p),
            (".offsets.i64", off_p),
            (".meta.jsonl", meta_p),
        ):
            download_file(data_vol, f"{tok_prefix}/test{suffix}", dst)
        with meta_p.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        return cs.TokenizedSplit(rows=rows, token_ids=cs.MmapTokenIds(tok_p, off_p)), True

    jsonl_p = work_dir / "test.jsonl"
    download_file(data_vol, f"{prefix}/test.jsonl", jsonl_p)
    with jsonl_p.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    split = cs.tokenize_split(rows, tokenizer, option_letters, for_eval=True)
    jsonl_p.unlink(missing_ok=True)
    return split, False


async def _run_base_eval_async(
    *,
    cluster_url: str,
    cluster_api_key: str,
    model_name: str,
    data_vol: Any,
    results_vol: Any,
    prefixes: list[str],
    result_prefix: str,
    eval_batch_size: int,
    eval_in_flight: int,
) -> dict[str, Any]:
    import tinker
    from transformers import AutoTokenizer

    import cluster_sweep as cs
    from decision import SUPPORTED_MODELS, letter_ids

    revision = SUPPORTED_MODELS.get(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    option_letters = letter_ids(tokenizer)
    tok_hash = cs.tokenizer_hash_for(model_name, revision)

    routed_url = cluster_url
    gateway = os.environ.get("OUTERPRODUCT_GATEWAY", "").strip()
    if gateway and routed_url and routed_url.startswith("https://"):
        from urllib.parse import urlsplit

        parsed = urlsplit(routed_url)
        if parsed.hostname:
            routed_url = (
                f"http://{gateway}:5052/_route/{parsed.hostname}{parsed.path}"
            ).rstrip("/")
            print(f"{cs.now_et()} routing via peer relay ({routed_url})", flush=True)
    service = tinker.ServiceClient(base_url=routed_url, api_key=cluster_api_key)
    loss_handle = await service.create_custom_loss(
        cs.decision_loss, {"logprobs": 2, "choice": 1, "weight": 1}
    )
    tc = await service.create_lora_training_client(
        model_name,
        rank=32,
        seed=0,
        train_mlp=True,
        train_attn=True,
        user_metadata={"lora_alpha": "64", "lora_dropout": "0.0"},
    )

    results: dict[str, Any] = {
        "model": model_name,
        "revision": revision,
        "tokenizer_hash": tok_hash,
        "tasks": {},
    }
    t_all = time.perf_counter()
    for prefix in prefixes:
        with tempfile.TemporaryDirectory() as td:
            print(f"{cs.now_et()} loading test split for {prefix}...", flush=True)
            split, used_cache = await asyncio.to_thread(
                _load_test_split,
                data_vol,
                prefix,
                tok_hash,
                tokenizer,
                option_letters,
                Path(td),
            )
            bs = min(eval_batch_size, 16) if split.max_length > 4096 else eval_batch_size
            metrics, _, secs = await cs.score_split_forward(
                tc,
                loss_handle,
                split,
                option_letters,
                class_weights=None,
                batch_size=bs,
                in_flight=eval_in_flight,
            )
            entry = {
                "rows": len(split.rows),
                "tokens": split.total_tokens,
                "max_length": split.max_length,
                "used_cache": used_cache,
                "seconds": round(secs, 2),
                "tok_per_s": round(split.total_tokens / max(secs, 1e-6), 1),
                **{k: float(v) for k, v in metrics.items()},
            }
            results["tasks"][prefix] = entry
            print(
                f"{cs.now_et()} BASE {prefix}: test AUC={entry.get('auc', float('nan')):.4f} "
                f"acc={entry.get('accuracy', float('nan')):.4f} nll={entry.get('nll', float('nan')):.4f} "
                f"({entry['rows']:,} rows, {entry['tokens']/1e6:.1f}M tok, {secs:.1f}s, {entry['tok_per_s']:,.0f} tok/s)",
                flush=True,
            )
            await results_vol.put.aio(
                f"{result_prefix}/results.json",
                (json.dumps(results, indent=2) + "\n").encode(),
            )

    results["total_seconds"] = round(time.perf_counter() - t_all, 2)
    await results_vol.put.aio(
        f"{result_prefix}/results.json",
        (json.dumps(results, indent=2) + "\n").encode(),
    )
    return results


async def remote_base_eval_driver(client: Any, payload: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    import cluster_sweep as cs

    base_url = getattr(client, "base_url", None)
    api_key = getattr(client, "_api_key", None)
    cluster_uid = payload["cluster_uid"]
    cluster_url = payload["cluster_url"]
    cluster_api_key = os.environ[cs.CLUSTER_KEY_ENV]
    run_uid = getattr(client, "run_uid", None) or f"run-{int(time.time())}"
    result_prefix = f"results/base-eval-2b/{run_uid}"

    data_vol = await client.volumes.from_name.aio(payload["data_volume"])
    results_vol = await client.volumes.from_name.aio(payload["results_volume"])

    try:
        return await _run_base_eval_async(
            cluster_url=cluster_url,
            cluster_api_key=cluster_api_key,
            model_name=payload["model"],
            data_vol=data_vol,
            results_vol=results_vol,
            prefixes=payload["prefixes"],
            result_prefix=result_prefix,
            eval_batch_size=int(payload["eval_batch_size"]),
            eval_in_flight=int(payload["eval_in_flight"]),
        )
    finally:
        if not payload.get("keep_cluster"):
            print(f"{cs.now_et()} deleting temporary cluster {cluster_uid}...", flush=True)
            await asyncio.to_thread(
                cs.delete_training_cluster, cluster_uid, base_url=base_url, api_key=api_key
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefixes", nargs="+", help="Dataset prefixes on --data-volume")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--gpu-type", default="H100")
    parser.add_argument("--trainer-gpus", type=int, default=2)
    parser.add_argument("--data-volume", default=DEFAULT_DATA_VOLUME)
    parser.add_argument("--results-volume", default=DEFAULT_RESULTS_VOLUME)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--eval-in-flight", type=int, default=16)
    parser.add_argument("--driver-cpu", type=int, default=8)
    parser.add_argument("--driver-memory-gib", type=int, default=32)
    parser.add_argument("--timeout-hours", type=float, default=6.0)
    parser.add_argument("--keep-cluster", action="store_true")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(HERE))
    import outerproduct as op

    import cluster_sweep as cs

    base_url, api_key = cs._outerproduct_auth()
    shapes = {args.model: {"gpus": args.trainer_gpus}}
    print(
        f"{cs.now_et()} creating {args.trainer_gpus}x {args.gpu_type} TrainingCluster for base test eval...",
        flush=True,
    )
    cluster_uid, cluster_url, cluster_api_key, cluster_region = (
        cs.create_training_cluster(
            name=f"relbench-base-eval-{int(time.time()) % 10000}",
            trainer_gpu_type=args.gpu_type,
            sample_on_trainers=True,
            base_model=args.model,
            trainer_shapes=shapes,
            base_url=base_url,
            api_key=api_key,
        )
    )
    print(
        f"{cs.now_et()} cluster {cluster_uid} ready at {cluster_url} (region={cluster_region})",
        flush=True,
    )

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
    for name in ("cluster_sweep.py", "decision.py", "sweep.py", "config/base.toml"):
        img = img.add_local_file(str(HERE / name), f"/app/{name}")

    payload = {
        "cluster_uid": cluster_uid,
        "cluster_url": cluster_url,
        "model": args.model,
        "data_volume": args.data_volume,
        "results_volume": args.results_volume,
        "prefixes": [p.strip("/") for p in args.prefixes],
        "eval_batch_size": args.eval_batch_size,
        "eval_in_flight": args.eval_in_flight,
        "keep_cluster": args.keep_cluster,
    }
    client = op.OuterProductClient(api_key=api_key, base_url=base_url)
    run_kwargs: dict[str, Any] = {
        "fn": remote_base_eval_driver,
        "args": (payload,),
        "image": img,
        "name": "relbench-base-eval-2b",
        "cpu": args.driver_cpu,
        "memory_bytes": args.driver_memory_gib << 30,
        "timeout": int(args.timeout_hours * 3600),
        "env_vars": {cs.CLUSTER_KEY_ENV: cs.cluster_key_secret(client, cluster_url, cluster_api_key)},
        "retry_strategy": op.RetryStrategy(max_attempts=1),
    }
    if cluster_region:
        run_kwargs["region"] = cluster_region
    handle = client.run(**run_kwargs)
    print(f"{cs.now_et()} submitted base eval Run {handle.uid}", flush=True)
    if not args.detach:
        res = handle.wait()
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
