"""
PharmaPulse Statistical Hypothesis Testing Module
=================================================
Rigorous statistical testing for drug review analysis:
- Two-sample t-tests / Mann-Whitney U tests
- Chi-square / Proportion tests
- Effect sizes (Cohen's d, odds ratio)
- Confidence intervals
- Multiple testing correction (Benjamini-Hochberg)

This module is critical for ZS Data Scientist alignment.
"""

import warnings
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import json

import pandas as pd
import numpy as np
from loguru import logger

from scipy import stats
from scipy.stats import (
    ttest_ind, mannwhitneyu, chi2_contingency, fisher_exact,
    pearsonr, spearmanr, normaltest, levene, shapiro
)
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.power import TTestIndPower


# ═══════════════════════════════════════════════════════════════════════════════
# DATA CLASSES & ENUMS
# ═══════════════════════════════════════════════════════════════════════════════

class TestType(Enum):
    T_TEST = "independent_t_test"
    MANN_WHITNEY = "mann_whitney_u"
    CHI_SQUARE = "chi_square"
    FISHER_EXACT = "fisher_exact"
    PROPORTION_Z = "proportion_z_test"
    CORRELATION = "correlation"


@dataclass
class HypothesisTestResult:
    """Container for hypothesis test results."""
    test_name: str
    test_type: TestType
    hypothesis: str
    statistic: float
    p_value: float
    effect_size: float
    effect_size_name: str
    effect_size_interpretation: str
    ci_lower: float
    ci_upper: float
    ci_level: float = 0.95
    n1: int = 0
    n2: int = 0
    mean1: Optional[float] = None
    mean2: Optional[float] = None
    std1: Optional[float] = None
    std2: Optional[float] = None
    alpha: float = 0.05
    reject_null: bool = False
    adjusted_p_value: Optional[float] = None
    notes: str = ""
    
    def to_dict(self) -> Dict:
        return {
            "test_name": self.test_name,
            "test_type": self.test_type.value,
            "hypothesis": self.hypothesis,
            "statistic": round(self.statistic, 4),
            "p_value": round(self.p_value, 6),
            "effect_size": round(self.effect_size, 4),
            "effect_size_name": self.effect_size_name,
            "effect_size_interpretation": self.effect_size_interpretation,
            "ci_lower": round(self.ci_lower, 4),
            "ci_upper": round(self.ci_upper, 4),
            "ci_level": self.ci_level,
            "n1": self.n1,
            "n2": self.n2,
            "mean1": round(self.mean1, 3) if self.mean1 else None,
            "mean2": round(self.mean2, 3) if self.mean2 else None,
            "reject_null": self.reject_null,
            "adjusted_p_value": round(self.adjusted_p_value, 6) if self.adjusted_p_value else None,
        }
    
    def __str__(self) -> str:
        decision = "REJECT H₀" if self.reject_null else "FAIL TO REJECT H₀"
        return f"""
{'='*70}
{self.test_name}
{'='*70}
Hypothesis: {self.hypothesis}

Test: {self.test_type.value}
Statistic: {self.statistic:.4f}
P-value: {self.p_value:.6f} {'***' if self.p_value < 0.001 else '**' if self.p_value < 0.01 else '*' if self.p_value < 0.05 else ''}
{f'Adjusted p-value (BH): {self.adjusted_p_value:.6f}' if self.adjusted_p_value else ''}

Effect Size ({self.effect_size_name}): {self.effect_size:.4f} ({self.effect_size_interpretation})
95% CI: [{self.ci_lower:.4f}, {self.ci_upper:.4f}]

Sample Sizes: n₁={self.n1}, n₂={self.n2}
{f'Group 1 Mean: {self.mean1:.3f} (SD={self.std1:.3f})' if self.mean1 else ''}
{f'Group 2 Mean: {self.mean2:.3f} (SD={self.std2:.3f})' if self.mean2 else ''}

Decision (α={self.alpha}): {decision}
{'='*70}
"""


# ═══════════════════════════════════════════════════════════════════════════════
# EFFECT SIZE CALCULATIONS
# ═══════════════════════════════════════════════════════════════════════════════

class EffectSizeCalculator:
    """Calculate and interpret effect sizes."""
    
    @staticmethod
    def cohens_d(group1: np.ndarray, group2: np.ndarray) -> Tuple[float, str]:
        """
        Calculate Cohen's d for two independent groups.
        
        d = (M1 - M2) / pooled_std
        """
        n1, n2 = len(group1), len(group2)
        var1, var2 = group1.var(ddof=1), group2.var(ddof=1)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
        
        d = (group1.mean() - group2.mean()) / pooled_std if pooled_std > 0 else 0
        
        # Interpretation (Cohen's conventions)
        abs_d = abs(d)
        if abs_d < 0.2:
            interpretation = "negligible"
        elif abs_d < 0.5:
            interpretation = "small"
        elif abs_d < 0.8:
            interpretation = "medium"
        else:
            interpretation = "large"
        
        return d, interpretation
    
    @staticmethod
    def odds_ratio(table: np.ndarray) -> Tuple[float, str]:
        """
        Calculate odds ratio from 2x2 contingency table.
        
        table: [[a, b], [c, d]]
        OR = (a*d) / (b*c)
        """
        a, b = table[0]
        c, d = table[1]
        
        # Add small constant to avoid division by zero
        odds_ratio = (a * d) / max(b * c, 1e-10)
        
        # Interpretation
        if odds_ratio < 0.5 or odds_ratio > 2:
            interpretation = "large"
        elif odds_ratio < 0.67 or odds_ratio > 1.5:
            interpretation = "medium"
        elif odds_ratio < 0.8 or odds_ratio > 1.2:
            interpretation = "small"
        else:
            interpretation = "negligible"
        
        return odds_ratio, interpretation
    
    @staticmethod
    def cramers_v(chi2: float, n: int, min_dim: int) -> Tuple[float, str]:
        """
        Calculate Cramér's V from chi-square statistic.
        
        V = sqrt(chi2 / (n * (min_dim - 1)))
        """
        v = np.sqrt(chi2 / (n * (min_dim - 1))) if n > 0 and min_dim > 1 else 0
        
        # Interpretation
        if v < 0.1:
            interpretation = "negligible"
        elif v < 0.3:
            interpretation = "small"
        elif v < 0.5:
            interpretation = "medium"
        else:
            interpretation = "large"
        
        return v, interpretation
    
    @staticmethod
    def correlation_interpretation(r: float) -> str:
        """Interpret correlation coefficient."""
        abs_r = abs(r)
        if abs_r < 0.1:
            return "negligible"
        elif abs_r < 0.3:
            return "weak"
        elif abs_r < 0.5:
            return "moderate"
        elif abs_r < 0.7:
            return "strong"
        else:
            return "very strong"


# ═══════════════════════════════════════════════════════════════════════════════
# HYPOTHESIS TESTS
# ═══════════════════════════════════════════════════════════════════════════════

class HypothesisTester:
    """
    Perform hypothesis tests on drug review data.
    """
    
    def __init__(self, alpha: float = 0.05, min_sample_size: int = 30):
        self.alpha = alpha
        self.min_sample_size = min_sample_size
        self.effect_calculator = EffectSizeCalculator()
        self.results: List[HypothesisTestResult] = []
    
    def _check_normality(self, data: np.ndarray) -> bool:
        """Check if data is approximately normal."""
        if len(data) < 8:
            return False
        try:
            _, p = normaltest(data)
            return p > 0.05
        except Exception:
            return False
    
    def _check_equal_variance(self, group1: np.ndarray, group2: np.ndarray) -> bool:
        """Check for equal variances (Levene's test)."""
        try:
            _, p = levene(group1, group2)
            return p > 0.05
        except Exception:
            return False
    
    def compare_ratings(
        self,
        group1: np.ndarray,
        group2: np.ndarray,
        name1: str,
        name2: str,
        context: str = ""
    ) -> HypothesisTestResult:
        """
        Compare ratings between two groups.
        Uses t-test if assumptions met, Mann-Whitney otherwise.
        """
        group1 = np.array(group1).astype(float)
        group2 = np.array(group2).astype(float)
        
        # Remove NaN
        group1 = group1[~np.isnan(group1)]
        group2 = group2[~np.isnan(group2)]
        
        hypothesis = f"H₀: Mean rating of {name1} = Mean rating of {name2}"
        if context:
            hypothesis += f" (for {context})"
        
        n1, n2 = len(group1), len(group2)
        
        # Check sample size
        if n1 < self.min_sample_size or n2 < self.min_sample_size:
            logger.warning(f"Small sample size: n1={n1}, n2={n2}")
        
        # Check assumptions
        normal1 = self._check_normality(group1)
        normal2 = self._check_normality(group2)
        equal_var = self._check_equal_variance(group1, group2)
        
        # Select test
        if normal1 and normal2 and n1 >= 30 and n2 >= 30:
            # Use t-test
            stat, p = ttest_ind(group1, group2, equal_var=equal_var)
            test_type = TestType.T_TEST
        else:
            # Use Mann-Whitney U
            stat, p = mannwhitneyu(group1, group2, alternative='two-sided')
            test_type = TestType.MANN_WHITNEY
        
        # Effect size
        effect_size, effect_interp = self.effect_calculator.cohens_d(group1, group2)
        
        # Confidence interval for difference in means
        mean_diff = group1.mean() - group2.mean()
        se_diff = np.sqrt(group1.var(ddof=1)/n1 + group2.var(ddof=1)/n2)
        t_crit = stats.t.ppf(0.975, df=n1+n2-2)
        ci_lower = mean_diff - t_crit * se_diff
        ci_upper = mean_diff + t_crit * se_diff
        
        result = HypothesisTestResult(
            test_name=f"Rating Comparison: {name1} vs {name2}",
            test_type=test_type,
            hypothesis=hypothesis,
            statistic=stat,
            p_value=p,
            effect_size=effect_size,
            effect_size_name="Cohen's d",
            effect_size_interpretation=effect_interp,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            n1=n1,
            n2=n2,
            mean1=group1.mean(),
            mean2=group2.mean(),
            std1=group1.std(ddof=1),
            std2=group2.std(ddof=1),
            alpha=self.alpha,
            reject_null=p < self.alpha,
        )
        
        self.results.append(result)
        return result
    
    def compare_proportions(
        self,
        count1: int,
        n1: int,
        count2: int,
        n2: int,
        name1: str,
        name2: str,
        event_name: str = "event"
    ) -> HypothesisTestResult:
        """
        Compare proportions between two groups.
        Uses z-test for proportions.
        """
        prop1 = count1 / n1 if n1 > 0 else 0
        prop2 = count2 / n2 if n2 > 0 else 0
        
        hypothesis = f"H₀: Proportion of {event_name} in {name1} = Proportion in {name2}"
        
        # Z-test for proportions
        counts = np.array([count1, count2])
        nobs = np.array([n1, n2])
        
        stat, p = proportions_ztest(counts, nobs, alternative='two-sided')
        
        # Confidence interval for difference in proportions
        prop_diff = prop1 - prop2
        se_diff = np.sqrt(prop1*(1-prop1)/n1 + prop2*(1-prop2)/n2)
        ci_lower = prop_diff - 1.96 * se_diff
        ci_upper = prop_diff + 1.96 * se_diff
        
        # Odds ratio as effect size
        table = np.array([[count1, n1-count1], [count2, n2-count2]])
        effect_size, effect_interp = self.effect_calculator.odds_ratio(table)
        
        result = HypothesisTestResult(
            test_name=f"Proportion Comparison: {event_name} ({name1} vs {name2})",
            test_type=TestType.PROPORTION_Z,
            hypothesis=hypothesis,
            statistic=stat,
            p_value=p,
            effect_size=effect_size,
            effect_size_name="Odds Ratio",
            effect_size_interpretation=effect_interp,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            n1=n1,
            n2=n2,
            mean1=prop1,
            mean2=prop2,
            alpha=self.alpha,
            reject_null=p < self.alpha,
        )
        
        self.results.append(result)
        return result
    
    def chi_square_test(
        self,
        contingency_table: np.ndarray,
        row_labels: List[str],
        col_labels: List[str],
        test_name: str = "Chi-Square Test"
    ) -> HypothesisTestResult:
        """
        Perform chi-square test of independence.
        """
        hypothesis = f"H₀: {row_labels[0]} and {col_labels[0]} are independent"
        
        chi2, p, dof, expected = chi2_contingency(contingency_table)
        
        n = contingency_table.sum()
        min_dim = min(contingency_table.shape)
        effect_size, effect_interp = self.effect_calculator.cramers_v(chi2, n, min_dim)
        
        result = HypothesisTestResult(
            test_name=test_name,
            test_type=TestType.CHI_SQUARE,
            hypothesis=hypothesis,
            statistic=chi2,
            p_value=p,
            effect_size=effect_size,
            effect_size_name="Cramér's V",
            effect_size_interpretation=effect_interp,
            ci_lower=0,
            ci_upper=1,
            n1=int(n),
            n2=dof,
            alpha=self.alpha,
            reject_null=p < self.alpha,
            notes=f"Degrees of freedom: {dof}"
        )
        
        self.results.append(result)
        return result
    
    def correlation_test(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_name: str,
        y_name: str,
        method: str = "pearson"
    ) -> HypothesisTestResult:
        """
        Test correlation between two variables.
        """
        x = np.array(x).astype(float)
        y = np.array(y).astype(float)
        
        # Remove NaN pairs
        mask = ~(np.isnan(x) | np.isnan(y))
        x, y = x[mask], y[mask]
        
        hypothesis = f"H₀: No correlation between {x_name} and {y_name}"
        
        if method == "pearson":
            r, p = pearsonr(x, y)
        else:
            r, p = spearmanr(x, y)
        
        # Confidence interval using Fisher transformation
        n = len(x)
        z = 0.5 * np.log((1+r)/(1-r)) if abs(r) < 1 else 0
        se = 1 / np.sqrt(n - 3) if n > 3 else 1
        z_lower = z - 1.96 * se
        z_upper = z + 1.96 * se
        ci_lower = (np.exp(2*z_lower) - 1) / (np.exp(2*z_lower) + 1)
        ci_upper = (np.exp(2*z_upper) - 1) / (np.exp(2*z_upper) + 1)
        
        interpretation = self.effect_calculator.correlation_interpretation(r)
        
        result = HypothesisTestResult(
            test_name=f"Correlation: {x_name} vs {y_name}",
            test_type=TestType.CORRELATION,
            hypothesis=hypothesis,
            statistic=r,
            p_value=p,
            effect_size=r,
            effect_size_name=f"{method.capitalize()}'s r",
            effect_size_interpretation=interpretation,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            n1=n,
            n2=n,
            alpha=self.alpha,
            reject_null=p < self.alpha,
        )
        
        self.results.append(result)
        return result
    
    def apply_multiple_testing_correction(self, method: str = "fdr_bh"):
        """
        Apply multiple testing correction to all results.
        
        Methods:
        - bonferroni: Bonferroni correction
        - fdr_bh: Benjamini-Hochberg FDR
        - fdr_by: Benjamini-Yekutieli FDR
        """
        if not self.results:
            return
        
        p_values = [r.p_value for r in self.results]
        
        reject, adjusted_p, _, _ = multipletests(
            p_values,
            alpha=self.alpha,
            method=method
        )
        
        for i, result in enumerate(self.results):
            result.adjusted_p_value = adjusted_p[i]
            result.reject_null = reject[i]
        
        logger.info(f"Applied {method} correction to {len(self.results)} tests")
    
    def get_summary(self) -> pd.DataFrame:
        """Get summary DataFrame of all test results."""
        return pd.DataFrame([r.to_dict() for r in self.results])
    
    def print_all_results(self):
        """Print all test results."""
        for result in self.results:
            print(result)


# ═══════════════════════════════════════════════════════════════════════════════
# PHARMA-SPECIFIC HYPOTHESIS TESTS
# ═══════════════════════════════════════════════════════════════════════════════

class DrugReviewTester:
    """
    Pre-built hypothesis tests for drug review analysis.
    """
    
    def __init__(self, df: pd.DataFrame, alpha: float = 0.05):
        self.df = df
        self.tester = HypothesisTester(alpha=alpha)
    
    def compare_drugs_for_condition(
        self,
        drug1: str,
        drug2: str,
        condition: str
    ) -> HypothesisTestResult:
        """
        Compare ratings of two drugs for a specific condition.
        
        Example: "Is Lexapro rated higher than Zoloft for Depression?"
        """
        drug_col = "drug_name_normalized" if "drug_name_normalized" in self.df.columns else "drug_name"
        cond_col = "condition_normalized" if "condition_normalized" in self.df.columns else "condition"
        
        mask1 = (self.df[drug_col].str.lower() == drug1.lower()) & \
                (self.df[cond_col].str.lower() == condition.lower())
        mask2 = (self.df[drug_col].str.lower() == drug2.lower()) & \
                (self.df[cond_col].str.lower() == condition.lower())
        
        ratings1 = self.df.loc[mask1, "rating"].dropna().values
        ratings2 = self.df.loc[mask2, "rating"].dropna().values
        
        if len(ratings1) < 10 or len(ratings2) < 10:
            logger.warning(f"Small sample: {drug1}={len(ratings1)}, {drug2}={len(ratings2)}")
        
        return self.tester.compare_ratings(
            ratings1, ratings2,
            drug1, drug2,
            context=condition
        )
    
    def compare_side_effect_rates(
        self,
        drug_class1: str,
        drug_class2: str,
        side_effect: str
    ) -> HypothesisTestResult:
        """
        Compare side effect mention rates between drug classes.
        
        Example: "Do SSRIs have higher nausea rate than SNRIs?"
        """
        # This requires pre-processing with side effect flags
        if "has_gastrointestinal" not in self.df.columns:
            logger.error("Side effect columns not found. Run NLP pipeline first.")
            return None
        
        # Map side effect to category column
        effect_col_map = {
            "nausea": "has_gastrointestinal",
            "headache": "has_neurological",
            "weight gain": "has_weight_metabolic",
            "insomnia": "has_neurological",
            "anxiety": "has_psychological",
            "sexual": "has_sexual",
        }
        
        effect_col = effect_col_map.get(side_effect.lower(), f"has_{side_effect.lower()}")
        
        if effect_col not in self.df.columns:
            logger.error(f"Side effect column {effect_col} not found")
            return None
        
        # Get drug class data (simplified - in practice map from config)
        drug_col = "drug_name_normalized" if "drug_name_normalized" in self.df.columns else "drug_name"
        
        # Count side effect mentions
        class1_mask = self.df[drug_col].str.lower().isin([drug_class1.lower()])
        class2_mask = self.df[drug_col].str.lower().isin([drug_class2.lower()])
        
        n1 = class1_mask.sum()
        n2 = class2_mask.sum()
        count1 = (self.df.loc[class1_mask, effect_col] == True).sum()
        count2 = (self.df.loc[class2_mask, effect_col] == True).sum()
        
        return self.tester.compare_proportions(
            count1, n1, count2, n2,
            drug_class1, drug_class2,
            event_name=f"{side_effect} mentions"
        )
    
    def test_sentiment_rating_correlation(self) -> HypothesisTestResult:
        """
        Test if sentiment score correlates with rating.
        """
        if "overall_sentiment" not in self.df.columns:
            logger.error("Sentiment column not found. Run NLP pipeline first.")
            return None
        
        return self.tester.correlation_test(
            self.df["overall_sentiment"].values,
            self.df["rating"].values,
            "Sentiment Score",
            "Rating"
        )
    
    def test_satisfaction_by_condition(self, conditions: List[str]) -> HypothesisTestResult:
        """
        Test if satisfaction rate differs by condition (chi-square).
        """
        cond_col = "condition_normalized" if "condition_normalized" in self.df.columns else "condition"
        
        # Build contingency table
        subset = self.df[self.df[cond_col].str.lower().isin([c.lower() for c in conditions])]
        
        contingency = pd.crosstab(
            subset[cond_col],
            subset["high_satisfaction"]
        ).values
        
        return self.tester.chi_square_test(
            contingency,
            row_labels=["Condition"],
            col_labels=["Satisfaction"],
            test_name=f"Satisfaction Independence: {', '.join(conditions)}"
        )
    
    def run_standard_tests(self) -> pd.DataFrame:
        """Run a standard battery of hypothesis tests."""
        logger.info("Running standard hypothesis tests...")
        
        results = []
        
        # 1. Correlation: Sentiment vs Rating
        if "overall_sentiment" in self.df.columns:
            r = self.test_sentiment_rating_correlation()
            if r:
                results.append(r)
        
        # 2. Top drugs comparison for Depression
        drug_col = "drug_name_normalized" if "drug_name_normalized" in self.df.columns else "drug_name"
        cond_col = "condition_normalized" if "condition_normalized" in self.df.columns else "condition"
        
        depression_drugs = self.df[
            self.df[cond_col].str.lower() == "depression"
        ][drug_col].value_counts().head(5).index.tolist()
        
        if len(depression_drugs) >= 2:
            for i in range(min(3, len(depression_drugs)-1)):
                r = self.compare_drugs_for_condition(
                    depression_drugs[i],
                    depression_drugs[i+1],
                    "Depression"
                )
                results.append(r)
        
        # Apply multiple testing correction
        self.tester.apply_multiple_testing_correction()
        
        return self.tester.get_summary()


# ═══════════════════════════════════════════════════════════════════════════════
# CLI / MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def run_hypothesis_tests(data_path: Optional[Path] = None) -> pd.DataFrame:
    """Run hypothesis tests on drug review data."""
    
    if data_path is None:
        data_path = Path("data/silver/reviews_nlp.parquet")
    
    if not data_path.exists():
        # Try basic silver
        data_path = Path("data/silver/reviews.parquet")
    
    if not data_path.exists():
        logger.error(f"Data not found: {data_path}")
        return pd.DataFrame()
    
    logger.info(f"Loading data from {data_path}")
    df = pd.read_parquet(data_path)
    
    tester = DrugReviewTester(df)
    results = tester.run_standard_tests()
    
    # Save results
    output_dir = Path("data/gold")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results.to_parquet(output_dir / "hypothesis_tests.parquet", index=False)
    results.to_csv(output_dir / "hypothesis_tests.csv", index=False)
    
    logger.info(f"Saved {len(results)} test results to {output_dir}")
    
    # Print results
    tester.tester.print_all_results()
    
    return results


if __name__ == "__main__":
    run_hypothesis_tests()
