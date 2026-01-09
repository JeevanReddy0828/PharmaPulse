from __future__ import annotations
import argparse
from pharmapulse.ingest.bronze import build_bronze
from pharmapulse.ingest.silver import build_silver
from pharmapulse.ingest.gold import build_gold
from pharmapulse.nlp.topics import train_lda_topics
from pharmapulse.retrieval.index import build_index
from pharmapulse.models.predict_rating import train_predictor

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="Run full pipeline")
    ap.add_argument("--bronze", action="store_true")
    ap.add_argument("--silver", action="store_true")
    ap.add_argument("--gold", action="store_true")
    ap.add_argument("--topics", action="store_true")
    ap.add_argument("--retrieval", action="store_true")
    ap.add_argument("--model", action="store_true")
    args = ap.parse_args()

    run_all = args.all or not any([args.bronze, args.silver, args.gold, args.topics, args.retrieval, args.model])

    if run_all or args.bronze:
        p = build_bronze()
        print(f"[bronze] wrote {p}")

    if run_all or args.silver:
        p = build_silver()
        print(f"[silver] wrote {p}")

    if run_all or args.gold:
        build_gold()
        print("[gold] wrote analytics tables")

    if run_all or args.topics:
        out = train_lda_topics()
        print(f"[topics] {out}")

    if run_all or args.retrieval:
        out = build_index()
        print(f"[retrieval] {out}")

    if run_all or args.model:
        art = train_predictor()
        print(f"[model] rmse={art.rmse:.3f} artifacts=({art.model_path}, {art.vectorizer_path})")

if __name__ == "__main__":
    main()
