#!/usr/bin/env python3
"""
PharmaPulse Main Pipeline Runner
================================
Run the complete data processing and analysis pipeline.

Usage:
    python run_pipeline.py --all           # Run everything (skips download if data exists)
    python run_pipeline.py --download      # Force download data
    python run_pipeline.py --process       # Run all processing (no download)
    python run_pipeline.py --ingest        # Just data ingestion
    python run_pipeline.py --nlp           # Just NLP processing
    python run_pipeline.py --models        # Train all models
    python run_pipeline.py --dashboard     # Launch dashboard
"""

import argparse
import subprocess
import sys
from pathlib import Path

from loguru import logger


def check_data_exists() -> bool:
    """Check if raw data already exists."""
    raw_dir = Path("data/raw")
    if not raw_dir.exists():
        return False
    
    # Check for parquet or csv files
    files = list(raw_dir.glob("*.parquet")) + list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.tsv"))
    return len(files) > 0


def check_silver_exists() -> bool:
    """Check if silver data already exists."""
    silver_path = Path("data/silver/reviews.parquet")
    return silver_path.exists()


def check_nlp_exists() -> bool:
    """Check if NLP-processed data exists."""
    nlp_path = Path("data/silver/reviews_nlp.parquet")
    return nlp_path.exists()


def run_data_download(force: bool = False):
    """Download data."""
    if not force and check_data_exists():
        logger.info("📦 Raw data already exists. Skipping download. Use --download to force.")
        return
    
    logger.info("📥 Downloading data...")
    original_argv = sys.argv
    sys.argv = ['download_data.py', '--source', 'auto']
    try:
        from scripts.download_data import main as download_main
        download_main()
    finally:
        sys.argv = original_argv


def run_ingestion():
    """Run data ingestion pipeline."""
    if not check_data_exists():
        logger.error("❌ No raw data found. Run with --download first.")
        return
    
    logger.info("🔄 Running data ingestion pipeline...")
    from src.ingest.pipeline import run_pipeline
    run_pipeline()


def run_nlp():
    """Run NLP pipeline."""
    if not check_silver_exists():
        logger.error("❌ No silver data found. Run --ingest first.")
        return
    
    logger.info("🧠 Running NLP pipeline...")
    from src.nlp.pipeline import NLPPipeline, NLPConfig
    pipeline = NLPPipeline(NLPConfig())
    pipeline.run()


def run_stats():
    """Run hypothesis tests."""
    if not check_silver_exists():
        logger.error("❌ No silver data found. Run --ingest first.")
        return
    
    logger.info("📊 Running statistical tests...")
    from src.stats.hypothesis_tests import run_hypothesis_tests
    run_hypothesis_tests()


def run_predictive_models():
    """Train predictive models."""
    if not check_silver_exists():
        logger.error("❌ No silver data found. Run --ingest first.")
        return
    
    logger.info("🤖 Training predictive models...")
    from src.models.train_predictor import DrugReviewPredictor, ModelConfig
    predictor = DrugReviewPredictor(ModelConfig())
    predictor.train_all()


def run_recommender():
    """Train recommender system."""
    if not check_silver_exists():
        logger.error("❌ No silver data found. Run --ingest first.")
        return
    
    logger.info("💡 Training recommender system...")
    from src.models.train_recommender import train_recommender
    train_recommender()


def run_retrieval():
    """Build retrieval index."""
    if not check_silver_exists():
        logger.error("❌ No silver data found. Run --ingest first.")
        return
    
    logger.info("🔍 Building retrieval index...")
    from src.retrieval.build_index import build_index
    build_index()


def run_dashboard():
    """Launch Streamlit dashboard."""
    logger.info("🚀 Launching dashboard...")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "src/dashboard/app.py",
        "--server.port", "8501"
    ])


def run_process_only():
    """Run all processing steps (no download)."""
    logger.info("=" * 60)
    logger.info("PharmaPulse Processing Pipeline")
    logger.info("=" * 60)
    
    steps = [
        ("Data Ingestion", run_ingestion),
        ("NLP Processing", run_nlp),
        ("Statistical Tests", run_stats),
        ("Predictive Models", run_predictive_models),
        ("Recommender", run_recommender),
        ("Retrieval Index", run_retrieval),
    ]
    
    for name, func in steps:
        try:
            logger.info(f"\n{'='*60}")
            logger.info(f"Step: {name}")
            logger.info(f"{'='*60}")
            func()
            logger.info(f"✅ {name} complete")
        except Exception as e:
            logger.error(f"❌ {name} failed: {e}")
            logger.warning("Continuing with next step...")
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ Processing Complete!")
    logger.info("=" * 60)


def run_all():
    """Run the complete pipeline (skips download if data exists)."""
    logger.info("=" * 60)
    logger.info("PharmaPulse Complete Pipeline")
    logger.info("=" * 60)
    
    # Check if data exists
    if check_data_exists():
        logger.info("📦 Raw data found. Skipping download.")
    else:
        logger.info("\n" + "=" * 60)
        logger.info("Step: Data Download")
        logger.info("=" * 60)
        try:
            run_data_download(force=False)
            logger.info("✅ Data Download complete")
        except Exception as e:
            logger.error(f"❌ Data Download failed: {e}")
            return
    
    # Run processing
    run_process_only()
    
    logger.info("\nTo launch the dashboard, run:")
    logger.info("  streamlit run src/dashboard/app.py")


def main():
    parser = argparse.ArgumentParser(description="PharmaPulse Pipeline Runner")
    parser.add_argument("--all", action="store_true", help="Run complete pipeline (skips download if data exists)")
    parser.add_argument("--download", action="store_true", help="Force download data")
    parser.add_argument("--process", action="store_true", help="Run all processing (no download)")
    parser.add_argument("--ingest", action="store_true", help="Run data ingestion")
    parser.add_argument("--nlp", action="store_true", help="Run NLP processing")
    parser.add_argument("--stats", action="store_true", help="Run hypothesis tests")
    parser.add_argument("--models", action="store_true", help="Train predictive models")
    parser.add_argument("--recommender", action="store_true", help="Train recommender")
    parser.add_argument("--retrieval", action="store_true", help="Build retrieval index")
    parser.add_argument("--dashboard", action="store_true", help="Launch dashboard")
    
    args = parser.parse_args()
    
    if args.all:
        run_all()
    elif args.download:
        run_data_download(force=True)
    elif args.process:
        run_process_only()
    elif args.ingest:
        run_ingestion()
    elif args.nlp:
        run_nlp()
    elif args.stats:
        run_stats()
    elif args.models:
        run_predictive_models()
    elif args.recommender:
        run_recommender()
    elif args.retrieval:
        run_retrieval()
    elif args.dashboard:
        run_dashboard()
    else:
        parser.print_help()
        print("\n" + "=" * 60)
        print("Quick commands:")
        print("  python run_pipeline.py --download   # Download data only")
        print("  python run_pipeline.py --process    # Process only (no download)")
        print("  python run_pipeline.py --all        # Full pipeline (smart download)")
        print("  python run_pipeline.py --nlp        # Just NLP step")
        print("  python run_pipeline.py --dashboard  # Launch dashboard")
        print("=" * 60)


if __name__ == "__main__":
    main()