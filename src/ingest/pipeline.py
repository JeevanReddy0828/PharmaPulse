"""
PharmaPulse Data Ingestion Pipeline
====================================
Bronze → Silver → Gold data processing (Windows compatible).
"""

import os
import re
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass

import pandas as pd
import numpy as np
from loguru import logger


@dataclass
class PipelineConfig:
    """Configuration for the ingestion pipeline."""
    raw_dir: Path = Path("data/raw")
    bronze_dir: Path = Path("data/bronze")
    silver_dir: Path = Path("data/silver")
    gold_dir: Path = Path("data/gold")
    min_review_length: int = 10
    max_review_length: int = 10000
    valid_rating_range: Tuple[int, int] = (1, 10)
    output_format: str = "parquet"


class BronzeProcessor:
    """Bronze Layer: Raw data cleaning."""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        
    def load_raw_data(self) -> pd.DataFrame:
        """Load raw data from files."""
        logger.info("Loading raw data...")
        
        dfs = []
        raw_dir = self.config.raw_dir
        
        for pattern in ["*.tsv", "*.csv", "*.parquet"]:
            for file_path in raw_dir.glob(pattern):
                logger.info(f"  Loading: {file_path.name}")
                
                if file_path.suffix == ".tsv":
                    df = pd.read_csv(file_path, sep="\t", encoding="utf-8", on_bad_lines="skip")
                elif file_path.suffix == ".csv":
                    df = pd.read_csv(file_path, encoding="utf-8", on_bad_lines="skip")
                elif file_path.suffix == ".parquet":
                    df = pd.read_parquet(file_path)
                else:
                    continue
                    
                dfs.append(df)
        
        if not dfs:
            raise FileNotFoundError(f"No data files found in {raw_dir}")
        
        combined = pd.concat(dfs, ignore_index=True)
        logger.info(f"  Loaded {len(combined):,} total records")
        
        return combined
    
    def standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names."""
        column_mapping = {
            "uniqueID": "unique_id",
            "drugName": "drug_name",
            "condition": "condition",
            "review": "review_text",
            "rating": "rating",
            "date": "review_date",
            "usefulCount": "useful_count",
            "drug": "drug_name",
            "text": "review_text",
        }
        
        df = df.rename(columns=column_mapping)
        return df
    
    def clean_text(self, text: str) -> str:
        """Clean review text."""
        if pd.isna(text):
            return ""
        
        text = str(text)
        text = re.sub(r"&\w+;", " ", text)
        text = re.sub(r"http\S+|www\.\S+", "[URL]", text)
        text = re.sub(r"\S+@\S+\.\S+", "[EMAIL]", text)
        text = re.sub(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "[PHONE]", text)
        text = re.sub(r"\s+", " ", text).strip()
        
        return text
    
    def process(self) -> pd.DataFrame:
        """Run bronze processing."""
        logger.info("=" * 60)
        logger.info("BRONZE LAYER PROCESSING")
        logger.info("=" * 60)
        
        df = self.load_raw_data()
        df = self.standardize_columns(df)
        
        if "review_text" in df.columns:
            logger.info("Cleaning review text...")
            df["review_text"] = df["review_text"].apply(self.clean_text)
        
        # Remove duplicates
        initial_count = len(df)
        if "review_text" in df.columns:
            df = df.drop_duplicates(subset=["drug_name", "condition", "review_text"], keep="first")
        logger.info(f"  Removed {initial_count - len(df):,} duplicates")
        
        # Validate
        if "review_text" in df.columns:
            df["review_length"] = df["review_text"].str.len()
            df = df[(df["review_length"] >= self.config.min_review_length) & 
                    (df["review_length"] <= self.config.max_review_length)]
        
        if "rating" in df.columns:
            df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
            min_r, max_r = self.config.valid_rating_range
            df = df[df["rating"].between(min_r, max_r)]
        
        df = df.dropna(subset=["drug_name", "review_text", "rating"])
        
        df["bronze_processed_at"] = datetime.now().isoformat()
        
        # Save
        self.config.bronze_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.config.bronze_dir / f"reviews.{self.config.output_format}"
        
        if self.config.output_format == "parquet":
            df.to_parquet(output_path, index=False)
        else:
            df.to_csv(output_path, index=False)
        
        logger.info(f"✅ Bronze data saved: {output_path}")
        logger.info(f"   Records: {len(df):,}")
        
        return df


class SilverProcessor:
    """Silver Layer: Feature enrichment."""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        
        self.drug_name_map = {
            "lexapro": "Lexapro", "escitalopram": "Lexapro",
            "zoloft": "Zoloft", "sertraline": "Zoloft",
            "prozac": "Prozac", "fluoxetine": "Prozac",
            "xanax": "Xanax", "alprazolam": "Xanax",
            "adderall": "Adderall", "vyvanse": "Vyvanse",
            "metformin": "Metformin", "lisinopril": "Lisinopril",
            "gabapentin": "Gabapentin", "omeprazole": "Omeprazole",
            "ambien": "Ambien", "zolpidem": "Ambien",
        }
        
        self.condition_map = {
            "depression": "Depression", "major depressive disorder": "Depression",
            "anxiety": "Anxiety", "generalized anxiety disorder": "Anxiety",
            "adhd": "ADHD", "attention deficit": "ADHD",
            "insomnia": "Insomnia", "sleep disorder": "Insomnia",
            "diabetes": "Diabetes Type 2", "type 2 diabetes": "Diabetes Type 2",
            "high blood pressure": "Hypertension", "hypertension": "Hypertension",
            "pain": "Chronic Pain", "chronic pain": "Chronic Pain",
            "bipolar": "Bipolar Disorder", "bipolar disorder": "Bipolar Disorder",
        }
    
    def load_bronze(self) -> pd.DataFrame:
        bronze_path = self.config.bronze_dir / f"reviews.{self.config.output_format}"
        if self.config.output_format == "parquet":
            return pd.read_parquet(bronze_path)
        return pd.read_csv(bronze_path)
    
    def normalize_drug_names(self, df: pd.DataFrame) -> pd.DataFrame:
        if "drug_name" not in df.columns:
            return df
        
        def normalize(name):
            if pd.isna(name):
                return "Unknown"
            name_lower = str(name).lower().strip()
            return self.drug_name_map.get(name_lower, str(name).title())
        
        df["drug_name_normalized"] = df["drug_name"].apply(normalize)
        return df
    
    def normalize_conditions(self, df: pd.DataFrame) -> pd.DataFrame:
        if "condition" not in df.columns:
            return df
        
        def normalize(cond):
            if pd.isna(cond):
                return "Unknown"
            cond_lower = str(cond).lower().strip()
            if cond_lower in self.condition_map:
                return self.condition_map[cond_lower]
            for key, value in self.condition_map.items():
                if key in cond_lower:
                    return value
            return str(cond).title()
        
        df["condition_normalized"] = df["condition"].apply(normalize)
        return df
    
    def add_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "review_text" not in df.columns:
            return df
        
        logger.info("Computing text features...")
        df["word_count"] = df["review_text"].str.split().str.len()
        df["sentence_count"] = df["review_text"].str.count(r"[.!?]+")
        df["exclamation_count"] = df["review_text"].str.count("!")
        df["question_count"] = df["review_text"].str.count(r"\?")
        
        return df
    
    def add_rating_categories(self, df: pd.DataFrame) -> pd.DataFrame:
        if "rating" not in df.columns:
            return df
        
        df["high_satisfaction"] = (df["rating"] >= 7).astype(int)
        df["rating_category"] = pd.cut(df["rating"], bins=[0, 3, 6, 10], labels=["Low", "Medium", "High"])
        
        return df
    
    def process(self) -> pd.DataFrame:
        logger.info("=" * 60)
        logger.info("SILVER LAYER PROCESSING")
        logger.info("=" * 60)
        
        df = self.load_bronze()
        logger.info(f"Loaded {len(df):,} records from bronze")
        
        df = self.normalize_drug_names(df)
        df = self.normalize_conditions(df)
        df = self.add_text_features(df)
        df = self.add_rating_categories(df)
        
        df["silver_processed_at"] = datetime.now().isoformat()
        
        # Save
        self.config.silver_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.config.silver_dir / f"reviews.{self.config.output_format}"
        
        if self.config.output_format == "parquet":
            df.to_parquet(output_path, index=False)
        else:
            df.to_csv(output_path, index=False)
        
        logger.info(f"✅ Silver data saved: {output_path}")
        logger.info(f"   Records: {len(df):,}")
        
        return df


class GoldProcessor:
    """Gold Layer: Aggregated analytics tables."""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
    
    def load_silver(self) -> pd.DataFrame:
        silver_path = self.config.silver_dir / f"reviews.{self.config.output_format}"
        if self.config.output_format == "parquet":
            return pd.read_parquet(silver_path)
        return pd.read_csv(silver_path)
    
    def create_drug_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Creating drug summary table...")
        
        drug_col = "drug_name_normalized" if "drug_name_normalized" in df.columns else "drug_name"
        
        summary = df.groupby(drug_col).agg({
            "rating": ["count", "mean", "std", "median"],
            "high_satisfaction": "mean",
        }).round(3)
        
        summary.columns = ["review_count", "avg_rating", "rating_std", "median_rating", "satisfaction_rate"]
        summary = summary.reset_index()
        summary = summary.rename(columns={drug_col: "drug_name"})
        summary = summary.sort_values("review_count", ascending=False)
        
        return summary
    
    def create_condition_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Creating condition summary table...")
        
        cond_col = "condition_normalized" if "condition_normalized" in df.columns else "condition"
        drug_col = "drug_name_normalized" if "drug_name_normalized" in df.columns else "drug_name"
        
        summary = df.groupby(cond_col).agg({
            "rating": ["count", "mean", "std"],
            "high_satisfaction": "mean",
            drug_col: "nunique",
        }).round(3)
        
        summary.columns = ["review_count", "avg_rating", "rating_std", "satisfaction_rate", "unique_drugs"]
        summary = summary.reset_index()
        summary = summary.rename(columns={cond_col: "condition"})
        
        return summary.sort_values("review_count", ascending=False)
    
    def create_drug_condition_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Creating drug-condition matrix...")
        
        drug_col = "drug_name_normalized" if "drug_name_normalized" in df.columns else "drug_name"
        cond_col = "condition_normalized" if "condition_normalized" in df.columns else "condition"
        
        matrix = df.groupby([drug_col, cond_col]).agg({
            "rating": ["count", "mean"],
            "high_satisfaction": "mean",
        }).round(3)
        
        matrix.columns = ["review_count", "avg_rating", "satisfaction_rate"]
        matrix = matrix.reset_index()
        matrix = matrix.rename(columns={drug_col: "drug_name", cond_col: "condition"})
        matrix = matrix[matrix["review_count"] >= 5]
        
        return matrix.sort_values("review_count", ascending=False)
    
    def process(self) -> Dict[str, pd.DataFrame]:
        logger.info("=" * 60)
        logger.info("GOLD LAYER PROCESSING")
        logger.info("=" * 60)
        
        df = self.load_silver()
        logger.info(f"Loaded {len(df):,} records from silver")
        
        tables = {
            "drug_summary": self.create_drug_summary(df),
            "condition_summary": self.create_condition_summary(df),
            "drug_condition_matrix": self.create_drug_condition_matrix(df),
        }
        
        self.config.gold_dir.mkdir(parents=True, exist_ok=True)
        
        for name, table in tables.items():
            if len(table) > 0:
                output_path = self.config.gold_dir / f"{name}.{self.config.output_format}"
                if self.config.output_format == "parquet":
                    table.to_parquet(output_path, index=False)
                else:
                    table.to_csv(output_path, index=False)
                logger.info(f"✅ {name}: {len(table):,} rows → {output_path}")
        
        return tables


def run_pipeline(config: Optional[PipelineConfig] = None) -> Dict[str, Any]:
    """Run the complete ingestion pipeline."""
    if config is None:
        config = PipelineConfig()
    
    logger.info("╔" + "═" * 58 + "╗")
    logger.info("║" + " PharmaPulse Data Ingestion Pipeline ".center(58) + "║")
    logger.info("╚" + "═" * 58 + "╝")
    
    results = {}
    
    bronze_processor = BronzeProcessor(config)
    results["bronze"] = bronze_processor.process()
    
    silver_processor = SilverProcessor(config)
    results["silver"] = silver_processor.process()
    
    gold_processor = GoldProcessor(config)
    results["gold"] = gold_processor.process()
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ PIPELINE COMPLETE")
    logger.info("=" * 60)
    
    return results


if __name__ == "__main__":
    run_pipeline()