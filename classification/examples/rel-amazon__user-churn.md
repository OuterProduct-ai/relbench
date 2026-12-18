# rel-amazon/user-churn

One training input of the entry [`refit.toml`](../config/rel-amazon__user-churn/refit.toml), decoded from the token IDs the model trains on.

- Dataset: `rel-amazon/user-churn-refit`, train split (train + validation rows), row 294. It is the median-length row among the 1,248,476 rows dated before the validation timestamp 2015-10-01.
- Entity: `customer_id` 979
- Seed time: 2015-01-01
- Target: `A` (option "Yes"), so `churn` = 1
- Prompt: 716 tokens

The model is scored at the last prompt token over the option letters `A` and `B`. The target is the letter.

```text
<|im_start|>system
Choose exactly one of the listed options. Reply with only its uppercase letter.<|im_end|>
<|im_start|>user
{"evidence": "Question: Churn for a customer is 1 if the customer does not review any product in the time window, else 0. The window is the 91 days after the prediction time.\n\nPrediction time: 2015-01-01. Rows dated before it are shown; 'd' is days before it.\n\n## customer: the entity\ncustomer_name: Tiger\n\n## review (with product): 5 rows, 38 to 1,339 d\nrows in the last 91 d: 1, 364 d: 1, 1,183 d: 2\ndays between dates with rows, latest first: 371, 871, 59\nin every row: verified: True\n- 2014-11-24 (38 d): rating: 5 | summary: Heroes | category: Books, Teen &amp; Young Adult, Education &amp; Reference | brand: Visit Amazon's Dennis Denenberg Page | title: 50 Heroes Every Kid Should Meet | price: 4.99\n- 2013-11-18 (409 d): rating: 5 | summary: Great for rhymes | category: Books, Children's Books, Animals | brand: Theo Le Sieg | title: In a People House (Beginner Books) | price: 2.67\n- 2011-07-01 (1,280 d): rating: 4 | summary: Great for inceasing vocabulary | category: Books, Children's Books, Education & Reference | brand: Visit Amazon's Kenneth Hodkinson Page | title: Wordly Wise 3000, Book 4, 2nd Edition | price: 21.49\n- 2011-05-03 (1,339 d): rating: 5 | summary: Multicultural | category: Books, Children's Books, Geography & Cultures | brand: Visit Amazon's Mem Fox Page | title: Whoever You Are | price: 12.47\n- 2011-05-03 (1,339 d): rating: 5 | summary: Great book for younger students | category: Books, Children's Books, Arts, Music &amp; Photography | brand: Visit Amazon's Tana Hoban Page | title: Shapes, Shapes, Shapes | price: 11.98\n\n## the question asked at earlier times: the 20 windows of 91 d before the prediction time, latest first, answered from the rows dated before it (- where it did not arise for this customer)\n-, -, -, yes, -, -, -, -, -, -, -, -, -, yes, -, -, -, -, -, -\nyes in 2 of the 2 windows where it arose", "criterion": "Churn for a customer is 1 if the customer does not review any product in the time window, else 0. The window is the 91 days after the prediction time.", "options": {"A": "Yes", "B": "No"}}<|im_end|>
<|im_start|>assistant
<think>

</think>


```
