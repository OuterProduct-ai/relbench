"""The decision model's records, prompt, scores and update order, shared by the RelBench scripts."""

import asyncio
import json
import math
from pathlib import Path

import numpy as np

SUPPORTED_MODELS = {"Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc"}  # model: pinned revision
LETTERS = "ABCDEFGHIJKLMNOP"
SYSTEM = "Choose exactly one of the listed options. Reply with only its uppercase letter."


async def _download(volume, key, target):
    response = await volume.get.aio(key)
    with target.open("wb") as stream:
        async for part in response.stream(min_chunk_size=5 * 1024 * 1024):
            stream.write(part)


def download_file(volume, key, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(_download(volume, key, target))
    return target


def read_records(path):
    """A JSONL split's records, without `_tokens`: a record's own copy would replace the prompt the model sees."""
    with Path(path).open() as stream:
        return [{k: v for k, v in json.loads(line).items() if k != "_tokens"} for line in stream]


def request(row):
    return json.dumps(
        dict(
            evidence=row["prompt"],
            criterion=row.get("criterion", "Choose the correct option."),
            options=dict(zip(LETTERS, row["options"], strict=False)),
        ),
        ensure_ascii=False,
    )


def chat(tokenizer, asked, **options):
    """Apply the chat template; templates without a system role get the instruction in the user turn."""
    settings = dict(add_generation_prompt=True, enable_thinking=False, **options)
    try:
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": asked}], **settings
        )
    except ValueError:
        return tokenizer.apply_chat_template([{"role": "user", "content": f"{SYSTEM}\n\n{asked}"}], **settings)


def prompt_text(tokenizer, asked):
    if not tokenizer.chat_template:
        return f"{SYSTEM}\n\n{asked}\n\nAnswer: "
    return chat(tokenizer, asked, tokenize=False)


def token_ids(tokenizer, row):
    asked = request(row)
    if not tokenizer.chat_template:
        return tokenizer(prompt_text(tokenizer, asked), add_special_tokens=True)["input_ids"]
    # Transformers 5 returns a BatchEncoding unless asked for the token IDs alone.
    return chat(tokenizer, asked, return_dict=False)


def letter_ids(tokenizer):
    ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(item) != 1 for item in ids) or len({item[0] for item in ids}) != len(ids):
        raise ValueError("decision model needs distinct single-token letters A-P")
    return [item[0] for item in ids]


def target(row):
    """A labeled decision record's probability over its options."""
    return row.get("target") or [float(index == row["answer"]) for index in range(len(row["options"]))]


def choice(row, scores):
    """The highest-scoring option's ID, or its index when the record has no option IDs."""
    index = max(range(len(scores)), key=scores.__getitem__)
    return row["option_ids"][index] if "option_ids" in row else index


def balanced_weights(rows):
    """Each option ID's weight, the inverse of its share of the training rows, scaled so the mean row weighs one.
    `rows` is read once, so a large file can stream through."""
    totals, count = None, 0
    for row in rows:
        if totals is None:
            totals = dict.fromkeys(row["option_ids"], 0.0)
        elif set(row["option_ids"]) != set(totals):
            raise ValueError("class weights need the same option_ids in every training record")
        for option_id, probability in zip(row["option_ids"], target(row), strict=True):
            totals[option_id] += probability
        count += 1
    frequency = {option_id: total / count for option_id, total in totals.items()}
    present = sum(value > 0 for value in frequency.values())
    raw = {option_id: 1 / (present * value) if value > 0 else 1.0 for option_id, value in frequency.items()}
    mean = sum(frequency[option_id] * weight for option_id, weight in raw.items())
    return {option_id: weight / mean for option_id, weight in raw.items()}


def correction(row, weights):
    """Logit offsets matching one record's option order."""
    return [math.log(weights[option_id]) for option_id in row["option_ids"]]


def probabilities(logits):
    """Softmax over one record's options."""
    values = np.asarray(logits, dtype=np.float64)
    values -= values.max()
    weights = np.exp(values)
    return (weights / weights.sum()).tolist()


def metric(name, targets, probabilities):
    """Accuracy, or AUROC with the first option as the positive one."""
    if name == "accuracy":
        return sum(
            max(range(len(p)), key=p.__getitem__) == max(range(len(t)), key=t.__getitem__)
            for t, p in zip(targets, probabilities, strict=True)
        ) / len(targets)
    return roc_auc([t[0] >= 0.5 for t in targets], [p[0] for p in probabilities])


def roc_auc(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("AUC needs both positive and negative records")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    edges = np.concatenate(([0], np.flatnonzero(np.diff(scores[order])) + 1, [len(scores)]))
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        ranks[order[start:end]] = (start + end + 1) / 2
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def updates(count, batch_size, seed, epoch):
    """Each update's row indices for one epoch: a new random order, cut every `batch_size` rows."""
    order = np.random.default_rng((seed, epoch)).permutation(count)
    return [order[start : start + batch_size] for start in range(0, count, batch_size)]
