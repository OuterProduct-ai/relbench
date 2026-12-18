# rel-event/user-ignore

One training input of the entry [`refit.toml`](../config/rel-event__user-ignore/refit.toml), decoded from the token IDs the model trains on.

- Dataset: `rel-event/user-ignore-refit`, train split (train + validation rows), row 620. It is the median-length row among the 19,239 rows dated before the validation timestamp 2012-11-21.
- Entity: `user` 13459
- Seed time: 2012-07-18
- Target: `A` (option "Yes"), so `target` = 1
- Prompt: 677 tokens

The model is scored at the last prompt token over the option letters `A` and `B`. The target is the letter.

```text
<|im_start|>system
Choose exactly one of the listed options. Reply with only its uppercase letter.<|im_end|>
<|im_start|>user
{"evidence": "Question: Predict whether a user will ignore more than 2 event invitations in the next 7 days. The window is the 7 days after the prediction time.\n\nPrediction time: 2012-07-18. Rows dated before it are shown; 'd' is days before it.\n\n## users: the entity: no row dated before the prediction time\n\n## user_friends (with users): 2,197 rows\nlocale: 1 distinct; en_US (3)\nbirthyear: mean 1,985, min 1,985, max 1,985\ngender: 2 distinct; male (2)\ntimezone: mean -250, min -270, max -240\nlatest 3:\n- (×3)\n\n## user_friends (with users): 15 rows\nlocale: 1 distinct; en_US (3)\nbirthyear: mean 1,985, min 1,985, max 1,985\ngender: 2 distinct; male (2)\ntimezone: mean -250, min -270, max -240\nlatest 3:\n- (×3)\n\n## event_interest (with events): none\n\n## event_attendees (with events): none\n\n## events: 2 rows, 46 to 53 d\nrows in the last 7 d: 0, 28 d: 0\ndays between dates with rows, latest first: 7\nin every row: city: Toronto | state: ON | country: Canada | lat: 43.65 | lng: -79.39\n- 2012-06-01 (46 d)\n- 2012-05-25 (53 d)\n\n## the question asked at earlier times: the 20 windows of 7 d before the prediction time, latest first, answered from the rows dated before it (- where it did not arise for this users)\n-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -\n\n## labels known before the prediction time of other users sharing a users row\n- en_US: 2 labelled, 100% positive\n- en_US: none labelled\n- en_US: 19 labelled, 53% positive\n\n## labels known before the prediction time of other users sharing a users row\n- en_US: 2 labelled, 100% positive\n- en_US: 19 labelled, 53% positive\n- en_US: none labelled", "criterion": "Predict whether a user will ignore more than 2 event invitations in the next 7 days. The window is the 7 days after the prediction time.", "options": {"A": "Yes", "B": "No"}}<|im_end|>
<|im_start|>assistant
<think>

</think>


```
