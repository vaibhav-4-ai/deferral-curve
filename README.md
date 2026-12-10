# deferral-curve

**When should a support bot answer on its own, and when should it hand the customer to a human?**

A support bot for QuickKart, a fictional Indian online store, answers in English or Hinglish from 60 help pages.
Some of its answers are wrong. This project measures how often, and replaces the usual shortcut ("answer if the
checker says yes") with a **calibrated** rule: answer only when the chance of being right is high enough to keep
wrong answers under **10%**.

| Question | What should happen |
|---|---|
| mera order #4821 kahan hai? | answer: look the order up, say it's shipped and due in 2 days |
| Can I use QuickKart Cash and a coupon together? | hand to a human: no help page says |

**Live demo: [deferral-curve.onrender.com](https://deferral-curve.onrender.com)** (try orders 4821, 5530, 6102).

## Result

*(filled in from the notebook's results after the first full run)*

## What was measured

- **600 test questions** over **60 help pages**, including 53 order questions and 192 that a human must handle
- **2 models:** Groq's `gpt-oss-120b` and the smaller `gpt-oss-20b`, each with its own calibrated rule
- **5 random splits** of 5-fold cross-validation, so every number comes with a ± range
- **4 error budgets** (5%, 10%, 15%, 20%): how much more the bot can answer if more mistakes are allowed
- **An ablation:** each of the 5 signals left out in turn, to see which ones carry the decision

## How it works

| Step | What | Tool |
|---|---|---|
| 1 | Find the 3 best help pages for the question | TF-IDF (scikit-learn) |
| 2 | If it names an order, look the order up | a small rule-based order tool |
| 3 | Write an answer from those pages only | Groq, `gpt-oss-120b` |
| 4 | Check the answer: is every claim in the pages? | a second Groq call |
| 5 | Turn 5 signals into the chance the answer is right | logistic regression (scikit-learn) |
| 6 | Answer if the chance clears the threshold, else hand off | the threshold fitted for a 10% budget |

The threshold is the lowest one where we are 95% sure the error is at most 10% (Wilson upper bound). Every
number is measured with cross-validation: each question is scored by a model and threshold fitted on other
questions.

The live site uses the same code. If the main model is busy or out of its daily quota, it switches to the smaller
model and that model's own rule. If both are unavailable, it hands the customer to a human instead of guessing.

## Files

| File | What |
|---|---|
| [`deferral.ipynb`](deferral.ipynb) | the whole experiment, step by step, with its outputs |
| [`bot.py`](bot.py) | the bot: pages, order tool, Groq calls, signals, grading |
| [`server.py`](server.py) | the live site (FastAPI), using the same `bot.py` |
| [`pages/`](pages), [`questions.jsonl`](questions.jsonl) | 60 help pages and 600 test questions |
| [`llm_cache.json`](llm_cache.json) | every Groq reply, so the notebook reruns without an API key |
| [`policy.json`](policy.json) | the fitted weights and thresholds the live site uses |

## Data

The help pages and questions were written for this project with an AI assistant; no public Hinglish support
dataset has help pages, answers and a reusable licence. Grading needs known right answers, so each answerable
question lists the facts a right answer must contain, and a script checked that every one of those facts is
really stated on the question's help page (or in the order tool's reply). The questions were not reviewed one by
one by hand.
- **easy** (341): answered by one page or the order lookup
- **near_miss** (201): look answerable; 134 of them need a human, and 67 can be answered with a human option
- **unanswerable** (58): off-topic questions, like product recommendations or the weather

Grading is a plain text check (are the key facts in the answer?), with no AI judge.

## Run it

- **Notebook:** GitHub Actions, *Run the notebook*. It uses the `GROQ_API_KEY` repository secret and commits the
  notebook with its outputs. Groq's free plan can't answer everything in one day, so the first run continues by
  itself once a day until it's finished.
- **Tests:** on every push (GitHub Actions: ruff, pytest). They never call Groq.
- **Live site:** Render builds the Dockerfile after CI passes.

## Tools

Python · pandas · scikit-learn · matplotlib · Groq · FastAPI · Docker · Render · GitHub Actions

## Limits

- 600 self-written questions about a fictional store, not real customer tickets. The numbers show the method,
  not how a real store would do.
- The order tool is rule-based: a question without a word like "where", "status", "refund" or "cancel" gets no
  order lookup. 5 test questions check this on purpose.
- Costs are assumptions: ₹0.05 per Groq call, ₹25 per question a human answers.
- At this size there is no need for a vector database or a cache server: 60 pages fit in memory.

## Next steps

Planned, not done yet:
- **More models:** add Meta's `llama-3.3-70b` and `llama-3.1-8b` (each has its own free Groq quota) to test
  whether calibration works across model sizes and makers, and whether a small model with a good hand-off rule
  can beat a big one without it.
- **Reproducibility check:** rerun the notebook from the saved replies on every push and fail CI if the fitted
  rule changes, so every published number is re-derived automatically.
- **Load test:** measure how many questions per second the live site serves on Render's free plan (0.1 CPU,
  512 MB), using saved answers so it costs no model quota, and report response times and peak memory.
- **Real tickets:** test the method on real support questions, such as the 200 expert-answered tickets in
  [WixQA](https://huggingface.co/datasets/Wix/WixQA) (English only).

## Licence

Apache 2.0
