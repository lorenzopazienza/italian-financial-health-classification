# Italian Financial Health Classification

Group project for the Grand Challenge course at LUISS Guido Carli (Prof. Irene Finocchi and Prof. Cosimo Poccianti, spring 2026), on a challenge set by [expert.ai](https://www.expert.ai/). The task is to classify Italian companies into four financial health classes, from A (healthy) to D (distressed), using their balance sheet and income statement data.

**Team:** Carla Direnzo, Tommaso Moriondo, Lorenzo Pazienza, and Eleonora Raimondo

## The task

- **Data:** anonymized panel data on Italian small and medium-sized companies, 2018 to 2023, provided by the course (not included in this repository).
- **Split:** training on 2018 to 2021 (11,828 company-years), prediction on 2022 to 2023 (5,811 company-years). The split is always by year, never random, to avoid temporal leakage.
- **Target:** `financial_health_class`, an ordered label (A, B, C, D). The classes are imbalanced: in the training set B is 59.3%, C 23.3%, D 8.9%, and A 8.5%.
- **Metric:** weighted F1 score.

## What we found and built

**Exploratory analysis.**
- Missing data carries signal: the 83 companies that stop filing after 2021 were all in class D in their last observed year.
- A few hard conditions (negative equity, debt above total assets, or extreme leverage) always correspond to class D.
- Every financial ratio follows the A to D order, and the class distribution is stable across years.

**Recovering the labelling rule.** A shallow decision tree (depth 6) on a handful of financial ratios reproduces the class label almost exactly: on 2021, held out from training, it reaches a weighted F1 of 0.998 (6 errors out of 2,922). The label is therefore largely a deterministic function of the ratios, and the tree makes that function readable.

**Routed pipeline for 2022 to 2023.**
1. Companies in terminal distress go directly to class D (14 companies, 0.2%).
2. Companies that are unusual with respect to the training data, measured by their Rayleigh energy λ on a graph Laplacian built with the [ArrowSpace](https://pypi.org/project/arrowspace/) library, go to a HistGradientBoosting fallback model (213 companies, 3.7%). On 2021 the fallback alone reaches a weighted F1 of 0.90.
3. All other companies are classified by the decision tree (5,584 companies, 96.1%).

The same λ is used to check that the 2022 to 2023 data stays close to the training distribution.

**Model comparison.** `02_training.ipynb` compares standard classifiers under the same time-based validation. The tuned random forest reaches a weighted F1 of 0.997, and target-shuffling and company-grouped checks rule out leakage.

## Repository contents

```text
notebooks/
  final.ipynb                      complete submitted notebook (EDA and routed pipeline)
  01_eda_finalpart.ipynb           exploratory data analysis
  02_training.ipynb                model comparison and leakage checks
  03_rule_spectral_pipeline.ipynb  decision tree, spectral routing, and fallback
documentations/EDA_findings.md     EDA findings and modeling decisions
presentation/
  EDA.pdf                          first presentation (23 March 2026)
  Spectral Analysis.pdf            final presentation (27 April 2026)
src/ifc/config.py                  paths, target, classes, and column groups
tests/tests_datasets.py            sanity checks on the datasets
pyproject.toml, uv.lock            dependencies
```

The presentations were prepared during the project, so some percentages in the slides come from earlier runs; the figures above are from the final notebooks.

## Running it

The project uses Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/lorenzopazienza/italian-financial-health-classification.git
cd italian-financial-health-classification
uv sync
uv pip install -e .
```

Place the course data files in `data/processed/` as `train_data.csv` and `test_features.csv`, then run the notebooks with `uv run jupyter lab`, and the tests with `uv run pytest tests/tests_datasets.py`.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The course data and challenge materials are not included and are not covered by this license.
