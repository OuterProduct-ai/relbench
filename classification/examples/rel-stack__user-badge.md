# rel-stack/user-badge

One training input of the entry [`refit.toml`](../config/rel-stack__user-badge/refit.toml), decoded from the token IDs the model trains on.

- Dataset: `rel-stack/user-badge-refit`, train split (train + validation rows), row 531. It is the median-length row among the 1,107,828 rows dated before the validation timestamp 2020-10-01.
- Entity: `UserId` 531
- Seed time: 2019-07-04
- Target: `B` (option "No"), so `WillGetBadge` = 0
- Prompt: 353 tokens

The model is scored at the last prompt token over the option letters `A` and `B`. The target is the letter.

```text
<|im_start|>system
Choose exactly one of the listed options. Reply with only its uppercase letter.<|im_end|>
<|im_start|>user
{"evidence": "Question: Predict if each user will receive in a new badge the next 2 years. The window is the 91 days after the prediction time.\n\nPrediction time: 2019-07-04. Rows dated before it are shown; 'd' is days before it.\n\n## users: the entity\nAccountId: 29,839\nDisplayName: KdgDev\nLocation: Ghent, Belgium\n\n## badges: 1 row, all dated 2010-08-04 (3,255 d)\n- Class: 3 | Name: Autobiographer | TagBased: False\n\n## comments (with posts): none\n\n## posts (with posts): none\n\n## votes (with posts): none\n\n## the question asked at earlier times: the 20 windows of 91 d before the prediction time, latest first, answered from the rows dated before it (- where it did not arise for this users)\nno, no, no, no, no, no, no, no, no, no, no, no, no, no, no, no, no, no, no, no\nyes in 0 of the 20 windows where it arose", "criterion": "Predict if each user will receive in a new badge the next 2 years. The window is the 91 days after the prediction time.", "options": {"A": "Yes", "B": "No"}}<|im_end|>
<|im_start|>assistant
<think>

</think>


```
