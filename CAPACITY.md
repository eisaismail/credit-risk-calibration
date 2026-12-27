# Which accounts enter a limited review queue?

Run after installation from the repository root.

    credit-risk --seed 42 --output-dir outputs/review
    python capacity.py outputs/review
    python -m unittest test_capacity

Keep the two prediction CSVs and `split_membership.csv` from the same run in `outputs/review`. The script requires both files to cover exactly the test IDs in the split manifest and checks that their outcomes agree. It then ranks calibrated probabilities within each batch. The fixed 5%, 10% and 20% budgets correspond to 300, 600 and 1,200 reviews per 6,000 records. A seeded permutation breaks ties. No threshold is fitted to test outcomes.

Captured defaults are expressed per 1,000 total accounts. Nondefaults count review slots used on accounts without the recorded event. Brier score describes all rows. Both model rows repeat the same boosting minus logistic contrast and its paired 95% percentile interval from 1,000 bootstrap resamples, reranking both models within each draw.

## Seed 42 results

| Review budget | Accounts reviewed | Defaults found by logistic regression | Defaults found by gradient boosting | Extra defaults per 1,000 accounts (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| 5% | 300 | 222 | 238 | +2.67 (+0.67 to +4.83) |
| 10% | 600 | 419 | 427 | +1.33 (−1.50 to +4.00) |
| 20% | 1,200 | 648 | 680 | +5.33 (+1.67 to +8.50) |

At 10% capacity, boosting found eight more observed defaults in the same 600 review slots. The interval spans zero at that budget.

The interval estimates case mix variability conditional on fixed fitted models and independent rows. It excludes refitting and time drift. The split has been studied before, so treat these results as exploratory. The counts measure how many observed defaults each queue contains.

Replayed with Python 3.12.16, NumPy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0. The workbook SHA-256 was `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`.

Data from I. Yeh (2009), [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI Machine Learning Repository, CC BY 4.0.
