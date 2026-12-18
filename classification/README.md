# Kronecker-2B classification

[Verify the submitted scores](../README.md#verify-the-scores) · [Reproduce training](#reproduce) · [Regression](../regression/)

[Hugging Face](https://huggingface.co/outerproduct/relbench) hosts the 92 LoRA adapters
(CC BY-NC 4.0) and each seed's test predictions.

These 12 binary classification tasks use Qwen3.5-2B. Dataset builds and sweep drivers use CPU
[Runs](https://docs.outerproduct.com/runs). Training uses the Tinker API on
[TrainingClusters](https://docs.outerproduct.com/training-clusters). Datasets and results live on
[Volumes](https://docs.outerproduct.com/volumes).

## Results

Test AUROC per task. Each task links to its configs. Each example is the median-length training row dated before the
task's validation timestamp, decoded from the token IDs the model trains on.

| Task | Base model | Post-trained Ensemble | Example |
|---|---|---|---|
| [rel-amazon/item-churn](config/rel-amazon__item-churn/) | 0.6743 | 0.8294 | [input](examples/rel-amazon__item-churn.md) |
| [rel-amazon/user-churn](config/rel-amazon__user-churn/) | 0.5143 | 0.7135 | [input](examples/rel-amazon__user-churn.md) |
| [rel-avito/user-clicks](config/rel-avito__user-clicks/) | 0.5688 | 0.6775 | [input](examples/rel-avito__user-clicks.md) |
| [rel-avito/user-visits](config/rel-avito__user-visits/) | 0.6283 | 0.6794 | [input](examples/rel-avito__user-visits.md) |
| [rel-event/user-ignore](config/rel-event__user-ignore/) | 0.8591 | 0.8909 | [input](examples/rel-event__user-ignore.md) |
| [rel-event/user-repeat](config/rel-event__user-repeat/) | 0.6072 | 0.7985 | [input](examples/rel-event__user-repeat.md) |
| [rel-f1/driver-dnf](config/rel-f1__driver-dnf/) | 0.6445 | 0.8464 | [input](examples/rel-f1__driver-dnf.md) |
| [rel-f1/driver-top3](config/rel-f1__driver-top3/) | 0.8919 | 0.9308 | [input](examples/rel-f1__driver-top3.md) |
| [rel-hm/user-churn](config/rel-hm__user-churn/) | 0.4019 | 0.7153 | [input](examples/rel-hm__user-churn.md) |
| [rel-stack/user-badge](config/rel-stack__user-badge/) | 0.8187 | 0.8947 | [input](examples/rel-stack__user-badge.md) |
| [rel-stack/user-engagement](config/rel-stack__user-engagement/) | 0.8376 | 0.9103 | [input](examples/rel-stack__user-engagement.md) |
| [rel-trial/study-outcome](config/rel-trial__study-outcome/) | 0.5985 | 0.7825 | [input](examples/rel-trial__study-outcome.md) |
| **Mean** | 0.6704 | **0.8058** | |

- **Post-trained Ensemble** is the submitted prediction: the equal-weight logit mean of 8 seeds' chosen checkpoints
  (6 for amazon).
- **Base model** is the untrained Qwen3.5-2B on each entry's own test prompts.

## Method

No task-specific feature engineering. A single database-agnostic serializer renders each entity's relational neighborhood as text — the raw related rows plus generic summaries (counts, recent-window means, earlier labels from the task's own SQL) — and the same code runs on all 12 tasks. The per-database choices only change what the prompt includes: which columns or tables to drop, how many characters a text value keeps, and which of the serializer's generic rules a record uses (such as adding grandchildren). All are listed below.

Per-database prompt choices. Columns and tables are dropped before serialization; caps are characters per text value
and per cell; by default text values are kept whole and cells are capped at 120. The flags are in each refit.toml's `build` steps and the rules in its
`data.rules`.

| Database / task | Dropped | Caps (text / cell) | Rules beyond `question,once,ages,windows,past,focus` |
|---|---|---|---|
| rel-event (both tasks) | columns `c_1..c_100`, `c_other` ([config](config/rel-event__user-ignore/refit.toml)) | whole / 120 | — |
| rel-amazon/item-churn | columns `review_text`, `customer_name` ([config](config/rel-amazon__item-churn/refit.toml)) | 250 / 80 | — |
| rel-amazon/user-churn | columns `review_text`, `description` ([config](config/rel-amazon__user-churn/refit.toml)) | 120 / 80 | — |
| rel-stack/user-engagement | tables `postHistory`, `postLinks`; columns `Body`, `Text`, `ContentLicense`, `UserDisplayName`, `OwnerDisplayName`; user columns `AboutMe`, `WebsiteUrl` ([config](config/rel-stack__user-engagement/refit.toml)) | 120 / 80 | `grandchildren` ([config](config/rel-stack__user-engagement/refit.toml)) |
| rel-stack/user-badge | tables `postHistory`, `postLinks`; columns `Body`, `Text`, `ContentLicense`, `UserDisplayName`, `OwnerDisplayName` ([config](config/rel-stack__user-badge/refit.toml)) | 200 / 80 | `grandchildren` ([config](config/rel-stack__user-badge/refit.toml)) |
| rel-avito/user-clicks | — | whole / 120 | `grandchildren` ([config](config/rel-avito__user-clicks/refit.toml)) |
| rel-trial/study-outcome | — | whole / 120 | uses only `question,once,ages,past` ([config](config/rel-trial__study-outcome/refit.toml)) |
| rel-avito/user-visits, rel-f1 (both), rel-hm | — | whole / 120 | — |

- **Records.** Each task row (an entity at a prediction time) becomes one text prompt from the database alone: a
  generic serializer (`serializer/`) writes the entity's own row, the rows
  that point at it (summarized, latest listed), optionally grandchildren, and the task's own question. It uses only
  rows dated strictly before the prediction time; each dataset build runs a leak audit (`audit.py`) that rebuilds
  records from the cut database and requires them identical. The `rules` per task choose what a record shows.
- **Model.** `Qwen/Qwen3.5-2B` (revision `15852e8c16360a2fea060d615a32b45270f8a8fc`) with a rank-32 LoRA (alpha 64,
  dropout 0.1, attention and MLP), read as a decision model: the answer is the softmax over the two option letters
  A ("Yes") and B ("No") at the last prompt position, trained with cross-entropy over those letters, class-balanced where
  the sweep says so. Adam (0.9, 0.999, eps 1e-8, weight decay 0.01, grad clip 1.0), 5% linear warmup then linear
  decay to zero.
- **Configs.** Each task has `config/<db>__<task>/`: `refit.toml` is the submitted entry, and `train.toml` (or, for
  rel-avito/user-clicks, `folds.toml`), where present, the train-only run that sets its length. Each is read over `config/base.toml`
  and trains one recipe with 2 to 8 seeds, all at once as separate LoRAs on one TrainingCluster (`cluster_sweep.py`);
  its seeds may also be split over several clusters and joined afterwards (`blend.py merge`). Seeds set the data
  order and LoRA init.
- **Lengths.** A train+val refit trains for a fixed number of updates: the checkpoint where its train-only run's
  seed-averaged validation loss is lowest, converted to epochs and then to updates on train+val. The four largest
  tasks (rel-amazon and rel-stack, both tasks each) have no train-only run; their refits train 1 epoch, fixed in
  advance.
- **rel-avito/user-clicks.** Activity changes from 2015-05-12: the number of distinct users per day doubles. So,
  following [reldfs](https://github.com/KenWuqianghao/reldfs), this task picks its length on forward folds instead of the
  official validation anchor, and refits through the last anchor whose label window closes by the 2015-05-14 test
  timestamp. The folds are anchors 2015-05-09 and 2015-05-10, labelled by RelBench's `task.make_table` with the task's
  4-day windows (`prep_folds.py`). Every saved checkpoint of the train-only runs (`folds.toml`) is scored on
  both. The length is the step with the lowest equal-weight mean of the two folds' seed-mean NLL: update 1,200 (0.44
  epochs), mean 0.1135 (05-09 0.1213, 05-10 0.1058). The refit trains 0.44 epochs on every daily anchor through
  2015-05-10: 2,284 updates.
- **Ensembles.** Every entry submits `equal/logit`: the unweighted mean, in logit space, of each seed's final
  checkpoint, which fits nothing on validation.

## How the rules are satisfied

**No data at or after the prediction time.**
- **Source.** The data are RelBench's hosted files, `stanford-star/relbench-v1` at revision `21d7284d`. They hold
  whole databases, as with `get_db(upto_test_timestamp=False)`. Every cut is made per prediction row.
- **Dated rows.** A record describes one entity at one prediction time (its seed). Before the serializer decides
  any format or writes any text, it cuts every dated table to rows dated strictly before the seed
  (`serializer/serialize.py`: every table read filters to rows dated before the seed). The cut applies to:
  - the entity's own row;
  - the rows pointing at it, and the rows those rows point at;
  - grandchildren;
  - every count, age, recent-window mean and listed row.

  Seeds fall at midnight, so rows dated on the seed day are left out. RelBench's own cut is inclusive.
- **Undated tables** are shown as RelBench hosts them: amazon `product`, `customer`; avito `AdsInfo`,
  `Category`, `Location`, `UserInfo`; event `user_friends`; f1 `drivers`, `constructors`, `circuits`; hm
  `article`, `customer`; trial `conditions`, `interventions`, `sponsors`, `facilities`.

  On the test seeds, 46 (user-repeat) and 301 (user-ignore) `user_friends` rows point at users who joined
  after the seed. They are counted, but those users' columns are blank.
- **Earlier outcomes (`past`).** A record shows the task's own SQL answered for the 20 windows ending at or
  before the seed. The SQL runs on views that hold only rows dated before the seed. No record reads RelBench's
  label tables.

  On rel-f1 these windows line up with earlier test windows. Their values are recomputed from rows dated
  before the seed.
- **Training labels close at or before the test timestamp.**
  - Train-only sweeps use RelBench's train table.
  - Refits add its validation table, or rebuild anchors with the task's SQL.
  - `prep_daily.py` and `prep_official.py merge` refuse any label window that reaches `test_timestamp`, and
    record each split's last window in the dataset metadata.
  - `merge_tokens.py` (the rel-hm refit) and `prep_folds.py` (the rel-avito/user-clicks folds) refuse any label
    window that runs past `test_timestamp`. Their last windows end on it.
- **Test records** are built by the same code as training records.
- **Leak audit.** Each build rebuilds sampled records from a copy of the database cut before each seed, and
  fails unless the text is identical (`serializer/audit.py`).
  - Tasks up to 30,000 rows: every row is checked.
  - Larger tasks: 50–100 rows at the first, middle and last seed of each split.
  - The audit covers dated rows. Column values inside earlier rows are listed under Disclosures.
- **Entity sets** are RelBench's task tables, as for every entrant.

**Test labels are not used.**
- Selection uses the training objective, validation loss.
  - Where a train-only sweep exists, a refit's length is the checkpoint of that sweep with the lowest seed-mean validation loss, in epochs.
- Every entry submits the equal-weight logit mean of its seeds.
- Recipe, length, loss weighting and training windows come from validation by rules written down first.
- Test labels were never used for selection. Train-only sweeps also logged test scores for a few checkpoints, for
  monitoring only; no choice used them. Otherwise test labels are read only to score the submitted predictions and
  to check the exported CSVs.

## Disclosures

- **Snapshot columns.** Records drop every row dated at or after the prediction time. But some columns of earlier
  rows hold the state of the database at its dump date:
  - **rel-stack `users`:** `AboutMe`, `DisplayName`, `Location` and `WebsiteUrl` are as of the 2023-09 dump.
    user-badge keeps `AboutMe` (its first 200 characters); user-engagement drops `AboutMe` and `WebsiteUrl`. In
    63 of the 255,360 user-badge test rows, the `AboutMe` text shown names a year from 2021 to 2023.
  - **rel-trial `studies`** (dated by `start_date`): some fields are filled in or updated on ClinicalTrials.gov
    after a study starts. These are `enrollment` with `enrollment_type` "Actual", `baseline_population`,
    `number_of_groups`, `detailed_descriptions` and `brief_summaries`. Outcome fields such as `why_stopped` and
    completion dates are not in the table.
- **Real names.** Prompts keep the database's own text, including names:
  - F1 drivers, constructors and races;
  - trial titles and sponsors;
  - Amazon products and brands.
- **Training windows.** The amazon and stack-badge refits train on recent quarters, chosen on validation by one
  rule: start at the first quarterly anchor whose train+val positive rate is closest to validation's. That is
  2014-01-01 for item-churn, 2015-01-01 for user-churn and 2019-07-04 for user-badge. The stack-engagement refit
  trains on every official training anchor plus validation's.

## Reproduce

From the repository root, set `OUTERPRODUCT_API_KEY` in your environment
([Quickstart](https://docs.outerproduct.com/quickstart)). Each iteration builds one task's datasets,
starts an 8×H100 TrainingCluster and submits a driver Run. The loop launches all 12 tasks.

```sh
for config in classification/config/*/refit.toml; do
  uv run python classification/build.py "$(dirname "$config")" &&
    uv run python classification/train.py "$config" || break
done
```

Training runs asynchronously. Wait for all driver Runs to finish in the OuterProduct dashboard
before exporting the predictions and checking the scores.

```sh
uv run python classification/export_submission.py fetch out/classification
uv run python classification/export_submission.py write out/classification
uv run python -m relbench.submit out/classification/csv --out out/submission.zip
```

Where a task has one, each refit's length was chosen on validation by the task's `train.toml` (`folds.toml` for rel-avito/user-clicks), as its
config's comment says.
