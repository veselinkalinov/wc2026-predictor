# Rolling historical benchmark

Run from the root with the documented Python dependencies installed:

```sh
python -m scripts.temporal_benchmark
```

For each test year, the scaler, fixed logistic regression and Elo baseline draw rate learn only from rows before January 1 of that year. The Elo baseline divides the probability remaining after the draw using the pre-match rating difference. The linear model adds form, recent goal difference and venue. This experiment performs no candidate search or threshold tuning.

Each year's rows are held out from its fit. The snapshot was previously available for development, so this is a retrospective benchmark. It uses the checked-in feature matrix without re-auditing upstream feature provenance. The multiclass Brier here averages squared error across the three labels and matches. Both metrics are lower-is-better.

## Observed run

Snapshot SHA-256: 42a07e2193a9ce7469bc57f8844b50064f35042d7179cb961fbbb555b861ab06 Python 3.12.10, scikit-learn 1.5.1, pandas 2.2.2

| Evaluation year | Training rows | Evaluation rows | Elo log loss | Linear log loss | Elo Brier | Linear Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | 11072 | 959 | 0.9481 | 0.9151 | 0.1866 | 0.1789 |
| 2023 | 12031 | 1040 | 0.8920 | 0.8579 | 0.1747 | 0.1680 |
| 2024 | 13071 | 1229 | 0.9235 | 0.8997 | 0.1820 | 0.1769 |
| 2025 | 14300 | 995 | 0.8618 | 0.8150 | 0.1681 | 0.1597 |

The linear model has lower log loss and Brier in these four windows. The separate [serving-model training code](../src/models/train.py) compares candidates on a later period and selects a winner from that comparison. Report its winning scores as selection-window results. The fixed benchmark does not change the serving model.
