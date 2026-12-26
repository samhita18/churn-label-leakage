# When a churn model scores 0.99, look for the answer in its inputs

[![tests](https://github.com/samhita18/churn-label-leakage/actions/workflows/tests.yml/badge.svg)](https://github.com/samhita18/churn-label-leakage/actions/workflows/tests.yml)

Our course project predicted customer churn with a BiLSTM + attention network and reported **0.99 AUC** on both a music
service (Sparkify) and a telecom company (Telco). Later I went back to check why. In both cases **the answer had leaked into
the inputs**. This repo finds each leak, measures what it was worth, and rebuilds the task as a real forecast.

![AUC falls as each leak is removed](results/auc.png)

| Data | What the model could see | Logistic regression | Gradient boosting | BiLSTM + attention |
|---|---|---:|---:|---:|
| Sparkify | <!-- everything, cancel pages included --> Everything, as in the notebook's first model | 1.00 | 1.00 | 0.99 |
| Sparkify | <!-- cancel pages removed --> Cancel pages removed, as in its final model | 0.91 | 0.92 | 0.90 |
| Sparkify | <!-- cancel pages and recency removed --> "Days since last visit" removed too | 0.66 | 0.63 | 0.78 |
| Sparkify | <!-- forecast --> **Real forecast:** only the past, predicting the next 14 days | 0.63 | 0.60 | 0.61 |
| Telco | <!-- sequences made from the answer --> The notebook's invented monthly charges | 0.84 | 0.85 | 0.97 |
| Telco | <!-- sequences made without the answer --> The same, without looking at the answer | 0.84 | 0.85 | 0.85 |

AUC from 5-fold cross-validation; 0.5 is guessing. Only the network reads the event and charge sequences; the other two see
counts and customer details, so the invented charges can't change their score. Bars in the chart are 95% intervals from resampling users.

## The leaks

1. **The label was a feature.** A user counts as churned if they visit "Cancellation Confirmation", and the number of visits
   to that page was one of the inputs. The notebook noticed this one and removed it.
2. **Recency gives it away.** "Days since last event" was measured at the end of the data. Someone who cancelled in October
   has been silent ever since, *because* they cancelled.
3. **The history ends at the cancellation.** Even without recency, the last 50 events of a churned user are the ones just
   before cancelling. The BiLSTM reads that ending, which is why it alone still scores 0.78.
4. **Invented data built from the answer.** Telco has no monthly history, so the notebook generated one, with a different
   shape for customers who churned (`if churn == 1: ...`). The network learned to read the generator.

The notebook also picked its settings and decision threshold by their score on the test set. I did not measure that one.

## The fair version

At six weekly dates, take every user who has not cancelled, use only what they did **before** that date, and predict who
cancels in the **next 14 days**. That gives 2,227 rows from 412 users, 122 of them followed by a
cancellation; all rows of a user stay on the same side of a split.

- Plain logistic regression scores highest, with AUC **0.63** (95% interval 0.58 to 0.69). That is modest but useful: the 10% of
  users it ranks highest cancel **2.3 times** as often as average.
- **The deep network adds nothing here.** Once the leaks are gone it is level with logistic regression on both datasets. Its big lead
  in the notebook came from the leaks.

## Run it

```bash
pip install -r requirements.txt
python src/data.py          # downloads both datasets (about 21 MB, 240 MB unzipped)
python src/run.py           # about 20 minutes on 2 CPU cores
python src/plot.py
python -m pytest -q         # needs no data
```

`src/features.py` has every setup side by side, leaky and fair.

## Limits

- Sparkify is Udacity's teaching dataset about an invented service: two months and 99 cancellations. The intervals are wide, and
  the numbers say little about a real company.
- Telco is a single snapshot with no dates, so it can only be cleaned, not turned into a real forecast.
- The networks were rebuilt in PyTorch with one fixed size, not the notebook's exact TensorFlow models. The notebook's scores were
  0.990 (Sparkify, 90 test users) and 0.985 (Telco).
- The original was a team project for a machine learning course. The leakage analysis and this code came after the course and are not part of the team's work.

[LinkedIn](https://linkedin.com/in/harisamhita)
