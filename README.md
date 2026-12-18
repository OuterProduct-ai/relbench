# Kronecker-2B on RelBench

OuterProduct fine-tuned Qwen3.5-2B with LoRA for 12 classification tasks and 9 regression tasks.
RelBench [validated all 21 tasks](https://github.com/stanford-star/relbench/issues/446#issuecomment-7684501028)
in [submission #446](https://github.com/stanford-star/relbench/issues/446).

## Reproduce

| Guide and code | Mean test score | Train from scratch | Submitted predictions |
|---|---:|---|---|
| [Classification](classification/) | 80.58% AUROC ↑ | [OuterProduct TrainingClusters](classification/README.md#reproduce) | [Classification ZIP](https://huggingface.co/datasets/outerproduct/relbench-submissions/resolve/76c5f72f391d0c10f85ee351c0e8214f38e4b61e/20261206T184538Z/submission-classification.zip) |
| [Regression](regression/) | 25.64% nMAE ↓ | [CUDA with RelArena](regression/README.md#reproduce) | [Regression ZIP](https://huggingface.co/datasets/outerproduct/relbench-submissions/resolve/0562fee6935086b9a473252fcc7ac91f69001e20/20261214T012007Z/submission-regression.zip) |

Classification averages logits across seeds. The [92 adapters and per-seed predictions](https://huggingface.co/outerproduct/relbench)
are public. Regression learns a distribution over target values. For F1, it predicts the difference
between the driver's finishing position and an estimate from recent races.

## Verify the scores

Download both ZIPs above into the repository root. Run the official RelBench scorer locally with
[uv](https://docs.astral.sh/uv/). Scoring requires no GPU or OuterProduct account.

```sh
echo '1c84edbdef90d26f11e13d28144d270703d609683d9072a7d8dcf4ca029a38f3  submission-classification.zip' | sha256sum -c -
echo '0573a32cd9affce6b20ec8dd7ba9943ebabf1a12ec2212e9d11d5d3240eb8978  submission-regression.zip' | sha256sum -c -
mkdir -p out/submitted
unzip -o submission-classification.zip -d out/submitted
unzip -o submission-regression.zip -d out/submitted
uv run python -m relbench.submit out/submitted --out out/verified.zip
```

Expect 12/12 valid classification tasks and 9/9 valid regression tasks.
The scorer also lists recommendation, which this submission omits.

The code uses the [PolyForm Noncommercial 1.0.0 license](LICENSE).
