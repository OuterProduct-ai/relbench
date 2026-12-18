"""A config's runs. A config (config/<db>__<task>/<role>.toml) names its base config, [set]s settings for every run
and gives a [grid] of values; each combination of grid values is one run, named <name>-<its values>, whose
settings are the base config's, then [set]'s, then its grid values. Outputs live in out/<name>/.
"""

import itertools
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
# Each config key, by [section] and name ("" for the top level), and the run setting it sets.
FIELDS = {
    ("", "task"): "task",
    ("model", "name"): "model",
    ("lora", "rank"): "rank", ("lora", "alpha"): "lora_alpha", ("lora", "dropout"): "lora_dropout", ("lora", "targets"): "lora_targets",
    ("training", "learning_rate"): "rate", ("training", "epochs"): "epochs", ("training", "batch_size"): "batch_size",
    ("training", "warmup_fraction"): "warmup_fraction", ("training", "lr_schedule"): "lr_schedule",
    ("training", "weight_decay"): "weight_decay", ("training", "class_weights"): "class_weights", ("training", "seed"): "seed",
    ("data", "rules"): "rules", ("data", "serializer"): "serializer",
    ("checkpoints", "every"): "every", ("checkpoints", "test_top"): "test_top",
    ("hardware", "gpu_type"): "gpu_type",
}  # fmt: skip


def setting(name, source):
    """The run setting of a config key: "section.key", or "task"."""
    place = tuple(name.split(".", 1)) if "." in name else ("", name)
    if place not in FIELDS:
        sys.exit(f"{source}: no setting {name}; the settings are those of config/base.toml")
    return FIELDS[place]


def flatten(raw, source):
    """A parsed base config's settings, by their run setting names."""
    found = {}
    for section, value in raw.items():
        for name, item in value.items() if isinstance(value, dict) else [(section, value)]:
            found[setting(f"{section}.{name}" if isinstance(value, dict) else name, source)] = item
    return found


def tag(name, value):
    """A grid value as part of a run name; a true or false setting as its name, or no- and its name."""
    if isinstance(value, bool):
        return ("" if value else "no-") + name.split(".")[-1].split("_")[0]
    return re.sub(r"[^a-z0-9]+", "-", str(value).lower().replace(".", "p")).strip("-")


def runs(path):
    """The config, and its runs: (run name, the grid's values, the full settings)."""
    sweep = tomllib.loads(Path(path).read_text())
    base_path = ROOT / sweep.get("base", "config/base.toml")
    base = flatten(tomllib.loads(base_path.read_text()), base_path)
    base |= {setting(name, path): value for name, value in sweep.get("set", {}).items()}
    grid = sweep.get("grid", {})
    for name in grid:
        setting(name, path)
    found = []
    for values in itertools.product(*grid.values()):
        chosen = dict(zip(grid, values, strict=True))
        tags = "-".join(tag(name, value) for name, value in chosen.items())
        run = "-".join([sweep["name"][: max(1, 59 - len(tags))].rstrip("-"), tags]) if tags else sweep["name"][:60]  # 60 at most, every grid value kept
        found.append((run, chosen, base | {setting(name, path): value for name, value in chosen.items()} | dict(run=run)))
    if len({run for run, _, _ in found}) < len(found):
        sys.exit(f"{path}: two runs share a name; shorten the config's name or its grid values")
    return sweep, found
