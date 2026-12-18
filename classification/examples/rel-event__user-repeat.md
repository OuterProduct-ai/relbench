# rel-event/user-repeat

One training input of the entry [`refit.toml`](../config/rel-event__user-repeat/refit.toml), decoded from the token IDs the model trains on.

- Dataset: `rel-event/user-repeat-refit`, train split (train + validation rows), row 675. It is the median-length row among the 2,927 rows dated before the validation timestamp 2012-11-21.
- Entity: `user` 4028
- Seed time: 2012-09-12
- Target: `A` (option "Yes"), so `target` = 1
- Prompt: 1,065 tokens

The model is scored at the last prompt token over the option letters `A` and `B`. The target is the letter.

```text
<|im_start|>system
Choose exactly one of the listed options. Reply with only its uppercase letter.<|im_end|>
<|im_start|>user
{"evidence": "Question: Predict whether a user will attend an event in the next 7 days if they have already attended an event in the last 14 days. The window is the 7 days after the prediction time.\n\nPrediction time: 2012-09-12. Rows dated before it are shown; 'd' is days before it.\n\n## users: the entity\nlocale: en_US\nbirthyear: 1,991\ngender: female\ntimezone: -240\n\n## user_friends (with users): 495 rows\nlocale: 1 distinct; en_US (3)\nbirthyear: mean 1990, min 1,990, max 1,991\ngender: 2 distinct; male (2)\ntimezone: mean -280, min -300, max -240\nlatest 3:\n- locale: en_US | gender: male | timezone: -300\n- (×2)\n\n## user_friends (with users): 3 rows\nin every row: locale: en_US\n- birthyear: 1,991 | gender: female | timezone: -240\n- birthyear: 1,990 | gender: male | timezone: -300\n- gender: male | timezone: -300\n\n## event_interest (with events): none\n\n## event_attendees (with events): 8 rows, 10 to 37 d\nrows in the last 7 d: 0, 28 d: 4\ndays between dates with rows, latest first: 8, 5, 7, 1, 6\n- 2012-09-01 (10 d): status: no | lat: 43.72 | lng: -79.34\n- 2012-09-01 (10 d): status: maybe | city: Toronto | state: ON | country: Canada | lat: 43.67 | lng: -79.39\n- 2012-08-24 (18 d): status: invited | city: Toronto | state: ON | country: Canada | lat: 43.66 | lng: -79.31\n- 2012-08-19 (23 d): status: invited | city: Toronto | state: ON | country: Canada | lat: 43.64 | lng: -79.42\n- 2012-08-12 (30 d): status: maybe | city: Toronto | state: ON | country: Canada | lat: 43.64 | lng: -79.35\n- 2012-08-12 (30 d): status: maybe | city: Toronto | state: ON | country: Canada | lat: 43.64 | lng: -79.42\n- 2012-08-11 (31 d): status: invited\n- 2012-08-05 (37 d): status: maybe | city: Toronto | state: ON | country: Canada | lat: 43.64 | lng: -79.42\n\n## events: none\n\n## the question asked at earlier times: the 20 windows of 7 d before the prediction time, latest first, answered from the rows dated before it (- where it did not arise for this users)\n-, -, no, no, yes, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -\nyes in 1 of the 3 windows where it arose\n\n## labels known before the prediction time of other users sharing a users row\n- en_US: none labelled\n- en_US: 2 labelled, 0% positive\n- en_US: 1 labelled, 0% positive\n\n## labels known before the prediction time of other users sharing a users row\n- en_US: 1 labelled, 0% positive\n- en_US: 2 labelled, 0% positive\n- en_US: none labelled\n\n## labels known before the prediction time of other users sharing a events row\n- any of its 8 events rows: 37 labelled, 16% positive", "criterion": "Predict whether a user will attend an event in the next 7 days if they have already attended an event in the last 14 days. The window is the 7 days after the prediction time.", "options": {"A": "Yes", "B": "No"}}<|im_end|>
<|im_start|>assistant
<think>

</think>


```
