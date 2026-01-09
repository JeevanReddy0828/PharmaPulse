# PharmaPulse — Social Listening + Drug Review Analytics + Recommender (ZS-style)

PharmaPulse is a portfolio-grade project that mirrors a real consulting analytics engagement:
- **Social listening / text mining** on patient drug reviews (topics, sentiment signals)
- **Hypothesis testing** (rating differences, side-effect mention rates, effect sizes, multiple testing correction)
- **High-dimensional modeling** (TF‑IDF + metadata → predictive model)
- **Retrieval** (semantic-like search over reviews using vector similarity)
- **Recommender** (condition-aware ranking using learned preference signals)

> This repo is designed to be runnable **locally** on a laptop. It also mirrors a “big data” layout
(Bronze/Silver/Gold tables) to map cleanly to Spark/Databricks/Azure language for resumes.

---

## Quick start

### 1) Create env + install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Download the dataset
Use the **UCI Drug Review** dataset (or Kaggle mirror) and place CSV files here:
```
data/raw/drugsComTrain_raw.csv
data/raw/drugsComTest_raw.csv
```
Expected columns include: `drugName, condition, review, rating, date, usefulCount`.

### 3) Run the full pipeline
```bash
python -m pharmapulse.run_pipeline --all
```

### 4) Launch dashboard
```bash
streamlit run pharmapulse/dashboard/app.py
```

---

## Outputs
After running the pipeline you will get:
- `data/bronze/reviews.parquet` (raw merged)
- `data/silver/reviews_clean.parquet` (cleaned)
- `data/gold/analytics.parquet` (aggregates for charts)
- `artifacts/topic_model/` (LDA topics + keywords)
- `artifacts/models/` (trained model + metrics)
- `artifacts/retrieval/` (vector index + metadata)
- `reports/ZS_style_case_study.md` (ready to convert to PDF)

---

## Project structure
```
pharmapulse/
  ingest/       # Bronze/Silver/Gold pipeline
  nlp/          # topic modeling + side-effect lexicon extraction
  stats/        # hypothesis testing + effect sizes + BH correction
  models/       # predictive + recommender components
  retrieval/    # similarity search over review text
  dashboard/    # Streamlit app
```
