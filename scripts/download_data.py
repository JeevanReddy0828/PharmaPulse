#!/usr/bin/env python3
"""
PharmaPulse Data Download Script
================================
Downloads the UCI Drug Review dataset from multiple sources.
"""

import os
import sys
import argparse
import zipfile
import requests
from pathlib import Path
from typing import Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download_from_huggingface() -> bool:
    """Download dataset from Hugging Face."""
    try:
        from datasets import load_dataset
        
        print("📥 Downloading from Hugging Face...")
        dataset = load_dataset("dd-n-kk/uci-drug-review-cleaned")
        
        # Save as parquet
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        
        if "train" in dataset:
            train_path = DATA_DIR / "drugsComTrain_raw.parquet"
            dataset["train"].to_parquet(train_path)
            print(f"✅ Saved training data: {train_path}")
            
        if "test" in dataset:
            test_path = DATA_DIR / "drugsComTest_raw.parquet"
            dataset["test"].to_parquet(test_path)
            print(f"✅ Saved test data: {test_path}")
            
        return True
        
    except Exception as e:
        print(f"❌ Hugging Face download failed: {e}")
        return False


def download_from_uci() -> bool:
    """Download dataset directly from UCI ML Repository."""
    UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00462/drugsCom_raw.zip"
    
    try:
        print("📥 Downloading from UCI ML Repository...")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        
        zip_path = DATA_DIR / "drugsCom_raw.zip"
        
        # Download with progress
        response = requests.get(UCI_URL, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total_size:
                    pct = (downloaded / total_size) * 100
                    print(f"\r  Progress: {pct:.1f}%", end="", flush=True)
        
        print("\n📦 Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(DATA_DIR)
        
        # Clean up zip
        zip_path.unlink()
        
        print(f"✅ Data extracted to: {DATA_DIR}")
        return True
        
    except Exception as e:
        print(f"❌ UCI download failed: {e}")
        return False


def download_from_kaggle() -> bool:
    """Download dataset from Kaggle (requires kaggle API key)."""
    try:
        import kaggle
        
        print("📥 Downloading from Kaggle...")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        
        kaggle.api.dataset_download_files(
            "jessicali9530/kuc-hackathon-winter-2018",
            path=str(DATA_DIR),
            unzip=True
        )
        
        print(f"✅ Data downloaded to: {DATA_DIR}")
        return True
        
    except Exception as e:
        print(f"❌ Kaggle download failed: {e}")
        print("   Make sure you have kaggle.json configured.")
        return False


def generate_synthetic_data() -> bool:
    """Generate synthetic drug review data for testing."""
    import pandas as pd
    import numpy as np
    from datetime import datetime, timedelta
    
    print("🔧 Generating synthetic drug review data...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    np.random.seed(42)
    
    # Drug and condition mappings
    drugs_conditions = {
        "Lexapro": ["Depression", "Anxiety"],
        "Zoloft": ["Depression", "Anxiety", "OCD"],
        "Prozac": ["Depression", "Anxiety", "Bulimia"],
        "Xanax": ["Anxiety", "Panic Disorder"],
        "Adderall": ["ADHD", "Narcolepsy"],
        "Vyvanse": ["ADHD", "Binge Eating"],
        "Ambien": ["Insomnia"],
        "Gabapentin": ["Neuropathic Pain", "Epilepsy"],
        "Metformin": ["Diabetes Type 2"],
        "Lisinopril": ["High Blood Pressure", "Heart Failure"],
        "Atorvastatin": ["High Cholesterol"],
        "Omeprazole": ["GERD", "Stomach Ulcers"],
        "Cymbalta": ["Depression", "Fibromyalgia", "Neuropathic Pain"],
        "Wellbutrin": ["Depression", "Smoking Cessation"],
        "Lamictal": ["Bipolar Disorder", "Epilepsy"],
    }
    
    # Review templates
    positive_templates = [
        "This medication has been a lifesaver for my {condition}. {side_effect_mention}",
        "After trying many medications, {drug} finally worked for me. {side_effect_mention}",
        "I've been on {drug} for {months} months and my {condition} symptoms have improved significantly.",
        "Great medication! {drug} helped me get my life back. {side_effect_mention}",
        "My doctor prescribed {drug} for {condition} and I'm so glad they did. Highly recommend.",
    ]
    
    negative_templates = [
        "Terrible experience with {drug}. The side effects were unbearable - {side_effects}.",
        "Did nothing for my {condition}. Waste of time and money. {side_effect_mention}",
        "{drug} made my {condition} worse. Had to stop taking it after {weeks} weeks.",
        "The {side_effects} from {drug} were not worth the minimal benefit.",
        "Would not recommend. {drug} caused severe {side_effects} and didn't help my {condition}.",
    ]
    
    neutral_templates = [
        "{drug} works okay for my {condition}. Some {side_effects} but manageable.",
        "Mixed feelings about {drug}. It helps with {condition} but I experience {side_effects}.",
        "Been on {drug} for {months} months. Works but nothing special. {side_effect_mention}",
        "Decent medication for {condition}. {side_effect_mention}",
        "{drug} is alright. Not great, not terrible for {condition}.",
    ]
    
    side_effects_list = [
        "nausea", "headache", "dizziness", "insomnia", "drowsiness",
        "weight gain", "weight loss", "dry mouth", "constipation",
        "fatigue", "anxiety", "brain fog", "loss of appetite",
        "sexual dysfunction", "mood swings", "tremors"
    ]
    
    records = []
    n_samples = 50000  # Generate 50K samples
    
    for i in range(n_samples):
        drug = np.random.choice(list(drugs_conditions.keys()))
        condition = np.random.choice(drugs_conditions[drug])
        
        # Generate rating (biased towards extremes like real reviews)
        rating_probs = [0.08, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.15, 0.17, 0.20]
        rating = np.random.choice(range(1, 11), p=rating_probs)
        
        # Select template based on rating
        if rating >= 8:
            template = np.random.choice(positive_templates)
        elif rating <= 3:
            template = np.random.choice(negative_templates)
        else:
            template = np.random.choice(neutral_templates)
        
        # Generate side effects mention
        n_side_effects = np.random.choice([0, 1, 2, 3], p=[0.3, 0.4, 0.2, 0.1])
        mentioned_effects = np.random.choice(side_effects_list, size=n_side_effects, replace=False)
        side_effects_str = " and ".join(mentioned_effects) if len(mentioned_effects) > 0 else "no major side effects"
        
        side_effect_mention = ""
        if n_side_effects > 0:
            side_effect_mention = f"I did experience some {side_effects_str}."
        
        # Fill template
        review = template.format(
            drug=drug,
            condition=condition,
            side_effects=side_effects_str,
            side_effect_mention=side_effect_mention,
            months=np.random.randint(1, 24),
            weeks=np.random.randint(1, 12)
        )
        
        # Random date in last 5 years
        days_ago = np.random.randint(0, 1825)
        date = (datetime.now() - timedelta(days=days_ago)).strftime("%B %d, %Y")
        
        # Useful count (higher for extreme ratings)
        useful_base = abs(rating - 5.5) * 10
        useful_count = int(max(0, useful_base + np.random.normal(0, 20)))
        
        records.append({
            "uniqueID": i + 1,
            "drugName": drug,
            "condition": condition,
            "review": review,
            "rating": rating,
            "date": date,
            "usefulCount": useful_count
        })
    
    df = pd.DataFrame(records)
    
    # Split into train/test
    train_size = int(0.8 * len(df))
    train_df = df.iloc[:train_size]
    test_df = df.iloc[train_size:]
    
    # Save
    train_df.to_csv(DATA_DIR / "drugsComTrain_raw.tsv", sep="\t", index=False)
    test_df.to_csv(DATA_DIR / "drugsComTest_raw.tsv", sep="\t", index=False)
    
    print(f"✅ Generated {len(train_df)} training and {len(test_df)} test samples")
    print(f"   Saved to: {DATA_DIR}")
    
    return True


def main():
    parser = argparse.ArgumentParser(description="Download UCI Drug Review dataset")
    parser.add_argument(
        "--source",
        choices=["huggingface", "uci", "kaggle", "synthetic", "auto"],
        default="auto",
        help="Data source to download from"
    )
    args = parser.parse_args()
    
    print("=" * 60)
    print("PharmaPulse Data Download")
    print("=" * 60)
    
    success = False
    
    if args.source == "auto":
        # Try sources in order
        for source_fn in [download_from_huggingface, download_from_uci, generate_synthetic_data]:
            if source_fn():
                success = True
                break
    elif args.source == "huggingface":
        success = download_from_huggingface()
    elif args.source == "uci":
        success = download_from_uci()
    elif args.source == "kaggle":
        success = download_from_kaggle()
    elif args.source == "synthetic":
        success = generate_synthetic_data()
    
    if success:
        print("\n" + "=" * 60)
        print("✅ Data download complete!")
        print("=" * 60)
        
        # List files
        print("\nDownloaded files:")
        for f in DATA_DIR.iterdir():
            size_mb = f.stat().st_size / (1024 * 1024)
            print(f"  - {f.name} ({size_mb:.1f} MB)")
    else:
        print("\n❌ All download methods failed.")
        print("   Try running with --source synthetic to generate test data.")
        sys.exit(1)


if __name__ == "__main__":
    main()
