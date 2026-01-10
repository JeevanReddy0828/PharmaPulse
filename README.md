# PharmaPulse 💊📊 - Live(https://pharmapulse-jeevan.streamlit.app/)

**Pharmaceutical Social Listening & Drug Experience Analytics Platform** 

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Business Problem

Pharmaceutical companies need to understand:
- What patients are saying about their medications
- Quantified drivers of satisfaction and side effects
- Evidence-based drug recommendations for specific conditions

**PharmaPulse** delivers end-to-end analytics on 215K+ patient drug reviews, combining NLP-based social listening, rigorous statistical hypothesis testing, predictive modeling, and a condition-specific recommender system.

## 📊 Key Results

| Metric | Value |
|--------|-------|
| **Reviews Processed** | 214,760 |
| **Side Effect Detection** | 44.4% (95,267 reviews) |
| **Topics Discovered** | 12 clinical themes |
| **Rating Prediction (RMSE)** | 2.35 |
| **Satisfaction Classifier (AUC-ROC)** | 0.88 |
| **Recommender (NDCG@5)** | 0.97 |

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           PharmaPulse Architecture                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐     ┌──────────────┐                  │
│  │   Raw Data   │───▶│    Bronze    │───▶│    Silver   │───▶ Gold Tables  │
│  │  (215K rows) │    │  (Cleaned)   │     │ (Enriched)   │                  │
│  └──────────────┘    └──────────────┘     └──────────────┘                  │
│                                                 │                           │
│                                                 ▼                           │
│                      ┌─────────────────────────────────────────┐            │
│                      │           NLP Pipeline                  │            │
│                      │  • Side Effect Extraction (9 categories)│            │
│                      │  • Sentiment Analysis                   │            │
│                      │  • Topic Modeling (LDA, 12 topics)      │            │
│                      └─────────────────────────────────────────┘            │
│                                                │                            │
│                                                ▼                            │
│                      ┌─────────────────────────────────────────┐            │
│                      │         Statistical Testing             │            │
│                      │  • Mann-Whitney U / t-tests             │            │
│                      │  • Effect sizes (Cohen's d)             │            │
│                      │  • Benjamini-Hochberg correction        │            │
│                      └─────────────────────────────────────────┘            │
│                                                │                            │
│         ┌──────────────────────────────────────┼──────────────────┐         │
│         ▼                                      ▼                  ▼         │
│  ┌─────────────┐              ┌─────────────────────┐    ┌─────────────┐    │
│  │ Predictive  │              │    Recommender      │    │  Retrieval  │    │
│  │   Models    │              │      System         │    │    Index    │    │
│  │ (XGBoost)   │              │ (Candidate+Ranking) │    │  (TF-IDF)   │    │
│  └─────────────┘              └─────────────────────┘    └─────────────┘    │
│         │                              │                        │           │
│         └──────────────────────────────┼────────────────────────┘           │
│                                        ▼                                    │
│                      ┌─────────────────────────────────────────┐            │
│                      │         Streamlit Dashboard             │            │
│                      │  • Social Listening Analytics           │            │
│                      │  • Hypothesis Testing Results           │            │
│                      │  • Drug Recommendations                 │            │
│                      │  • Semantic Search Interface            │            │
│                      └─────────────────────────────────────────┘            │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 📊 Dataset

**UCI Drug Review Dataset** (via Hugging Face)
- 214,760 patient drug reviews
- Features: drug name, condition, review text, rating (1-10), date, useful count
- 3,655 unique drugs, 787 conditions

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/pharmapulse.git
cd pharmapulse

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run Pipeline

```bash
# Download data + run all processing
python run_pipeline.py --all

# Or run individual steps:
python run_pipeline.py --download   # Download data only
python run_pipeline.py --process    # Process only (if data exists)
python run_pipeline.py --nlp        # Just NLP step
python run_pipeline.py --dashboard  # Launch dashboard
```

### Launch Dashboard

```bash
streamlit run src/dashboard/app.py
```

## 📁 Project Structure

```
pharmapulse/
├── data/
│   ├── raw/              # Original parquet files
│   ├── bronze/           # Cleaned, deduplicated
│   ├── silver/           # Enriched with NLP features
│   ├── gold/             # Aggregated analytics tables
│   └── index/            # TF-IDF retrieval index
├── models/               # Trained model artifacts
│   ├── rating_regressor.pkl
│   ├── satisfaction_classifier.pkl
│   ├── recommender.pkl
│   └── metrics.json
├── src/
│   ├── ingest/           # Bronze/Silver/Gold ETL
│   ├── nlp/              # Topic modeling, sentiment, side effects
│   ├── stats/            # Hypothesis testing
│   ├── models/           # Predictive + recommender
│   ├── retrieval/        # TF-IDF semantic search
│   └── dashboard/        # Streamlit app
├── scripts/
│   └── download_data.py
├── configs/
│   └── config.yaml
├── run_pipeline.py       # Main entry point
├── requirements.txt
└── README.md
```

## 🔬 Key Analyses

### 1. NLP & Social Listening

**Side Effect Extraction** (9 categories):
- Gastrointestinal, Neurological, Psychological
- Weight/Metabolic, Sexual, Cardiovascular
- Dermatological, Musculoskeletal, Withdrawal

**Topic Modeling** (LDA, 12 topics discovered):
- `anxiety_life_depression` - Mental health discussions
- `weight_lost_eat` - Weight-related experiences
- `sleep_night_panic` - Sleep and anxiety issues
- `stomach_symptoms_diarrhea` - GI side effects
- `pain_blood_pressure` - Cardiovascular concerns

### 2. Statistical Hypothesis Testing

Example results from pipeline:

```
══════════════════════════════════════════════════════════════════
Correlation: Sentiment Score vs Rating
══════════════════════════════════════════════════════════════════
Test: Pearson correlation
Statistic: 0.2868
P-value: 0.000000 ***
Effect Size: 0.29 (weak positive)
Decision: REJECT H₀ — Significant correlation exists
══════════════════════════════════════════════════════════════════

══════════════════════════════════════════════════════════════════
Rating Comparison: Zoloft vs Lexapro (Depression)
══════════════════════════════════════════════════════════════════
Test: Mann-Whitney U
P-value: 0.021 * (Adjusted BH: 0.042)
Effect Size (Cohen's d): -0.12 (negligible)
Zoloft Mean: 7.19 (n=1,223)
Lexapro Mean: 7.54 (n=1,009)
Decision: REJECT H₀ — Statistically significant difference
══════════════════════════════════════════════════════════════════
```

### 3. Predictive Modeling

| Model | Task | Metrics |
|-------|------|---------|
| Ridge Regression | Rating Prediction | RMSE: 2.35, R²: 0.48 |
| XGBoost Classifier | Satisfaction (High/Low) | AUC-ROC: 0.88 |

Features: TF-IDF (5,000), side effect flags, sentiment scores, text statistics

### 4. Recommender System

**Two-stage approach:**
1. **Candidate Generation**: Filter drugs by condition with popularity + effectiveness scoring
2. **Ranking Model**: XGBoost trained on drug-condition features

**Sample Recommendations:**
```
Depression:
  1. Tramadol (Rating: 9.4, Reviews: 57)
  2. Lexapro (Rating: 7.6, Reviews: 789)
  3. Citalopram (Rating: 7.4, Reviews: 439)

Anxiety:
  1. Valium (Rating: 9.3, Reviews: 106)
  2. Propranolol (Rating: 9.2, Reviews: 288)
  3. Klonopin (Rating: 8.7, Reviews: 226)
```

**Evaluation:**
| Metric | Value |
|--------|-------|
| NDCG@5 | 0.97 |
| NDCG@10 | 0.96 |
| Precision@5 | 0.79 |

### 5. Semantic Retrieval

TF-IDF based search with 10,000 features over 214K documents.

**Example Queries:**
```
Query: 'nausea and vomiting side effects'
  → [Metronidazole] Rating: 7 - "Nausea and vomiting for at least 6hrs"

Query: 'helped with my anxiety'
  → [Hydroxyzine] Rating: 8 - "Helped with my anxiety & depression"
```

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Data Processing | Pandas, Parquet |
| NLP | scikit-learn (TF-IDF, LDA), regex |
| ML Models | XGBoost, scikit-learn |
| Statistics | scipy, statsmodels |
| Retrieval | TF-IDF + cosine similarity |
| Dashboard | Streamlit, Plotly |
| Storage | Parquet (Bronze/Silver/Gold) |

## 🎯 Skills Demonstrated

| Skill Area | Implementation |
|------------|----------------|
| **Text Mining & NLP** | Side effect extraction, sentiment analysis, LDA topic modeling |
| **Statistical Testing** | t-tests, Mann-Whitney, chi-square, effect sizes, BH correction |
| **High-Dimensional Modeling** | TF-IDF (5K features), XGBoost, sparse matrices |
| **Retrieval Systems** | TF-IDF semantic search over 215K documents |
| **Predictive Modeling** | Rating regression (R²=0.48), satisfaction classification (AUC=0.88) |
| **Recommender Systems** | Candidate generation + XGBoost ranking (NDCG@5=0.97) |
| **Data Engineering** | ETL pipeline, Bronze/Silver/Gold architecture |

## 📄 License

MIT License

## 🔗 Links

- Dataset: [UCI Drug Review Dataset on Hugging Face](https://huggingface.co/datasets/lewtun/drug-reviews)