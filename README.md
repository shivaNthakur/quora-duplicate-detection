# Quora Question Pairs — Duplicate Detection (Sparse NLP Pipeline)

A classical NLP pipeline that predicts whether two Quora questions have the same intent, scaled to **204,290 question pairs** using memory-efficient sparse matrices.

## Experiment Results (204,290 Pairs, 80/20 Split)

| Iteration | Features | Random Forest | XGBoost | Logistic Regression |
| :--- | :--- | :---: | :---: | :---: |
| **1. BoW Baseline** | Sparse BoW (`min_df=5`, ~43.4k features) | 79% | 74% | 74% |
| **2. Preprocessing + 22 Features + BoW** | Cleaned text + 7 Basic + 8 Token + 3 Length + 4 Fuzzy + Sparse BoW | **83%** | **80%** | — |

## Key Engineering Highlights
* **Solved the Dense-Matrix RAM Bottleneck:** Replaced dense `.toarray()` (~228 GB RAM on 204k rows) with `scipy.sparse.hstack([num_sparse, q1_sparse, q2_sparse]).tocsr()`, keeping memory under ~100 MB.
* **Fast Fuzzy Matching:** Used C++-accelerated `rapidfuzz` instead of `fuzzywuzzy` to compute 4 fuzzy similarity features across 204k pairs in seconds.
* **Custom Text Preprocessing:** Lowercasing, currency/symbol normalization, contraction expansion, HTML stripping, and punctuation removal.

## Tech Stack
`Python` • `Pandas` • `Scikit-Learn` • `SciPy (Sparse)` • `XGBoost` • `NLTK` • `RapidFuzz` • `BeautifulSoup`

## References
* [FuzzyWuzzy: Fuzzy String Matching in Python — SeatGeek ChairNerd](https://chairnerd.seatgeek.com/fuzzywuzzy-fuzzy-string-matching-in-python/)
