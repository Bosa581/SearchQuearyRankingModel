# Anotherpedia Search Ranking

Orobosa Igbinovia, Alexander Shapiro, and Evan Sykowski

UML COMP 4220 - Machine Learning Final Project

## Goal

Creating a machine-learning model based on Google Search queries for the article-based website [Anotherpedia](https://anotherpedia.com/).

## Setup

Install the required Python libraries from the project folder:

```powershell
python -m pip install -r requirements.txt
```

## Run

Run both ranking methods and generate the comparison report:

```powershell
python train.py
```

The scripts use the CSV files in `dataset/`. Ranked predictions are saved to `dataset/model_ranked.csv` and `dataset/baseline_ranked.csv`; the evaluation comparison is written to `result.txt`.

## Main files

- `Models/model.py` — trains and evaluates the LambdaMART ranker.
- `Models/Baseline.py` — ranks candidates using TF-IDF similarity.
- `Models/evaluate.py` — compares both methods.
- `train.py` — runs the model, baseline, and comparison in sequence.
This project compares a LightGBM LambdaMART ranker with a TF-IDF baseline for ranking Anotherpedia articles against Google Search queries.

## Setup

Install the required Python libraries from the project folder:

```powershell
python -m pip install -r requirements.txt
```

## Run

Run both ranking methods and generate the comparison report:

```powershell
python train.py
```

The scripts use the CSV files in `dataset/`. Ranked predictions are saved to `dataset/model_ranked.csv` and `dataset/baseline_ranked.csv`; the evaluation comparison is written to `result.txt`.

## Main files

- `Models/model.py` — trains and evaluates the LambdaMART ranker.
- `Models/Baseline.py` — ranks candidates using TF-IDF similarity.
- `Models/evaluate.py` — compares both methods.
- `train.py` — runs the model, baseline, and comparison in sequence.
