# Which accounts enter a limited review queue?

Run after installation from the repository root.

    credit-risk --seed 42 --output-dir outputs/review
    python capacity.py outputs/review
    python -m unittest test_capacity

Keep individual scores local. The script aligns labels by row ID, then ranks calibrated probabilities within each batch. The fixed 5%, 10% and 20% budgets correspond to 300, 600 and 1,200 reviews per 6,000 records. A seeded permutation breaks ties. No threshold is fitted to test outcomes.

Captured defaults are expressed per 1,000 total accounts. Nondefaults count review slots used on accounts without the recorded event. Brier score describes all rows. Both model rows repeat the same boosting minus logistic contrast and its paired 95% percentile interval from 1,000 bootstrap resamples, reranking both models within each draw.

This estimates case mix variability conditional on fixed fitted models and independent rows. It excludes refitting and time drift. This split has been studied before. Treat results as exploratory and do not infer prevented losses, causal effects or lending suitability.
