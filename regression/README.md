# Kronecker-2B regression

[Verify the submitted scores](../README.md#verify-the-scores) · [Reproduce training](#reproduce) · [Classification](../classification/)

[Submission #446](https://github.com/stanford-star/relbench/issues/446) covers 826,913 regression predictions.
The [nine task scores](results.csv) average to 25.6393% nMAE. Lower is better.

## Method

The models fine-tune Qwen3.5-2B on the target database (`--in-context no`). A cumulative ordinal
loss trains a distribution over target values. The LoRA and head learning rates are 6e-5 and 3e-4.

Eight tasks use the [Kronecker system](https://github.com/dmbeaglehole/relarena/tree/6f1263d7b43c78cdb03d5e3ffa20d4c4487c6162/packages/relarena/src/relarena/models/kronecker)
with RelArena's time-censored splits and system seed 0. The exporter maps predictions to RelBench 3.1 by entity and date.

For F1 driver-position, refresh history strictly before each prediction date. The estimate averages the
driver's last six grid positions, last six finishes and the last known constructor's twelve most recent
finishes. Use 13 when history is absent. The model predicts the residual. Break ties between starts by
race and result ID. Training windows end before validation, and refit windows end before test.

Average the probabilities from seeds 42 and 43 before decoding. A six-epoch scan on 7,453 training rows
selected the mean at update 525 by MAE on 499 validation rows. Refit both seeds for 561 updates on 7,952 rows.
The other eight predictions are unchanged.

## Reproduce

Run from the repository root on a CUDA machine. Preparation and export use RelBench 3.1.
Training uses the pinned RelArena source and its RelBench 2.1.2 task definitions. Use an empty directory
for a new experiment. Rerunning a task resumes its own checkpoints.

```bash
git clone https://github.com/dmbeaglehole/relarena .local/relarena
git -C .local/relarena checkout --detach 6f1263d7b43c78cdb03d5e3ffa20d4c4487c6162
uv run python regression/prepare.py out/regression/raw

for task in rel-f1/driver-position rel-trial/site-success rel-amazon/item-ltv rel-hm/item-sales rel-stack/post-votes \
            rel-amazon/user-ltv rel-avito/ad-ctr rel-event/user-attendance rel-trial/study-adverse
do
    PYTHONPATH="$PWD/.local/relarena/packages/relarena/src:$PWD/.local/relarena/packages/relarena-core/src" \
        uv run --no-project --python 3.12 --with-requirements regression/requirements.txt \
        python regression/train.py "$task" out/regression/raw
done

uv run python regression/export.py out/regression/raw out/regression
```

The exporter checks every key, runs the official scorer and verifies the ZIP against the validated CSVs.
