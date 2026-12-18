# rel-avito/user-visits

One training input of the entry [`refit.toml`](../config/rel-avito__user-visits/refit.toml), decoded from the token IDs the model trains on.

- Dataset: `rel-avito/user-visits-refit`, train split (train + validation rows), row 1,187. It is the median-length row among the 347,529 rows dated before the validation timestamp 2015-05-08.
- Entity: `UserID` 4055
- Seed time: 2015-04-26
- Target: `A` (option "Yes"), so `num_click` = 1
- Prompt: 763 tokens

The model is scored at the last prompt token over the option letters `A` and `B`. The target is the letter.

```text
<|im_start|>system
Choose exactly one of the listed options. Reply with only its uppercase letter.<|im_end|>
<|im_start|>user
{"evidence": "Question: Predict whether each customer will visit more than one ad in the next 4 days. The window is the 4 days after the prediction time.\n\nPrediction time: 2015-04-26. Rows dated before it are shown; 'd' is days before it.\n\n## UserInfo: the entity\nUserAgentID: 12,505\nUserAgentOSID: 20\nUserDeviceID: 2,014\nUserAgentFamilyID: 85\n\n## VisitStream (with AdsInfo): 29 rows, all dated 2015-04-25 (0 d)\nin every row: IPID: 479,618 | IsContext: 0\nPrice: mean 2.426e+05, min 97,500, max 322,000\nTitle: 14 distinct; Renault Sandero, 2012 (5), Skoda Fabia, 2006 (4), Skoda Octavia, 2007 (3), Skoda Fabia, 2007 (3)\nlatest 8:\n- Price: 187,000 | Title: Renault Logan, 2011\n- Price: 180,000 | Title: Renault Logan, 2012\n- Price: 187,000 | Title: Renault Logan, 2011\n- Price: 160,500 | Title: Renault Logan, 2006\n- Price: 310,000 | Title: Renault Sandero, 2012\n- Price: 322,000 | Title: Renault Sandero, 2012\n- Price: 305,000 | Title: Renault Sandero, 2011\n- Price: 322,000 | Title: Renault Sandero, 2012\n\n## SearchInfo (with Location, Category): 1 row, all dated 2015-04-25 (0 d)\n- IPID: 479,618 | IsUserLoggedOn: 1 | Level: 2 | RegionID: 47 | CityID: 1,974 | Category.Level: 2 | ParentCategoryID: 6 | SubcategoryID: 45\n\n## PhoneRequestsStream (with AdsInfo): none\n\n## the question asked at earlier times: the 20 windows of 4 d before the prediction time, latest first, answered from the rows dated before it (- where it did not arise for this UserInfo)\nyes, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -\nyes in 1 of the 1 windows where it arose\n\n## labels known before the prediction time of other UserInfo sharing a AdsInfo row\n- any of its 22 AdsInfo rows: 4 labelled, 100% positive", "criterion": "Predict whether each customer will visit more than one ad in the next 4 days. The window is the 4 days after the prediction time.", "options": {"A": "Yes", "B": "No"}}<|im_end|>
<|im_start|>assistant
<think>

</think>


```
