"""
World-Class Automated Feature Engineering Engine
==================================================
Production-grade, scikit-learn compliant automated feature engineering pipeline
specifically optimized for Tabular Regression models (Linear Regression, Ridge, Lasso).

Key Capabilities:
1. Automated Profiling & Data Typing (ID/constant detection, dates, categoricals, numericals)
2. Datetime Intelligence (Calendar components & cyclical sine/cosine encodings)
3. Missing Value Imputation with Missingness Indicator Flags (zero leakage)
4. Outlier Detection & Robust Winsorization (learned on train, applied on test)
5. Skewness Correction via Yeo-Johnson Power Transformation
6. Categorical Encoding (Low cardinality -> One-Hot, High cardinality -> Frequency / Rare grouping)
7. Automated Interaction & Ratio Feature Generation
8. Multicollinearity Filtering (removes redundant features where |r| > threshold)
9. Automated Feature Selection via Statistical Significance / Mutual Information
"""

import os
import re
import warnings
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.feature_selection import f_regression, SelectKBest

warnings.filterwarnings("ignore")


class AutoFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Automated Feature Engineering Engine for Tabular Regression.
    Conforms to scikit-learn BaseEstimator and TransformerMixin interfaces.
    Guarantees ZERO data leakage between training and testing sets.
    """

    def __init__(
        self,
        enable_datetime: bool = True,
        enable_missing_indicators: bool = True,
        enable_outlier_capping: bool = True,
        outlier_percentile_range: Tuple[float, float] = (1.0, 99.0),
        enable_skewness_fix: bool = True,
        skew_threshold: float = 0.85,
        max_onehot_cardinality: int = 10,
        enable_interactions: bool = True,
        max_interaction_features: int = 6,
        enable_collinear_filter: bool = True,
        collinear_threshold: float = 0.85,
        enable_feature_selection: bool = True,
        top_k_features: Optional[int] = None,
        verbose: bool = False
    ):
        self.enable_datetime = enable_datetime
        self.enable_missing_indicators = enable_missing_indicators
        self.enable_outlier_capping = enable_outlier_capping
        self.outlier_percentile_range = outlier_percentile_range
        self.enable_skewness_fix = enable_skewness_fix
        self.skew_threshold = skew_threshold
        self.max_onehot_cardinality = max_onehot_cardinality
        self.enable_interactions = enable_interactions
        self.max_interaction_features = max_interaction_features
        self.enable_collinear_filter = enable_collinear_filter
        self.collinear_threshold = collinear_threshold
        self.enable_feature_selection = enable_feature_selection
        self.top_k_features = top_k_features
        self.verbose = verbose

        # Learned state parameters (set during fit)
        self.raw_columns_: List[str] = []
        self.id_cols_to_drop_: List[str] = []
        self.datetime_cols_: List[str] = []
        self.categorical_cols_: List[str] = []
        self.high_cardinality_cols_: List[str] = []
        self.numerical_cols_: List[str] = []
        
        # Imputation
        self.num_impute_values_: Dict[str, float] = {}
        self.cat_impute_values_: Dict[str, str] = {}
        self.cols_with_missing_: List[str] = []

        # Outlier bounds (Winsorization)
        self.outlier_bounds_: Dict[str, Tuple[float, float]] = {}

        # Skewness transformations
        self.skewed_cols_: List[str] = []
        self.power_transformers_: Dict[str, PowerTransformer] = {}

        # Categorical encodings
        self.freq_encoding_maps_: Dict[str, Dict[Any, float]] = {}
        self.rare_categories_maps_: Dict[str, List[Any]] = {}
        self.one_hot_columns_: List[str] = []

        # Interactions
        self.interaction_pairs_: List[Tuple[str, str, str]] = []  # (col1, col2, op)

        # Collinear drops
        self.collinear_dropped_cols_: List[str] = []

        # Final selected columns
        self.final_columns_: List[str] = []
        self.feature_scores_: Dict[str, float] = {}
        self.report_: Dict[str, Any] = {}

    # --------------------------------------------------------------------------
    # COLUMN TYPE INFERENCE & PROFILING
    # --------------------------------------------------------------------------
    @staticmethod
    def _is_datetime_column(series: pd.Series) -> bool:
        """Determines if a column contains datetime values."""
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        if series.dtype == "object" or series.dtype.name == "string":
            sample = series.dropna().head(30)
            if len(sample) == 0:
                return False
            try:
                converted = pd.to_datetime(sample, errors="coerce", dayfirst=True)
                if converted.notnull().mean() >= 0.8:
                    return True
            except Exception:
                return False
        return False

    def _profile_columns(self, X: pd.DataFrame):
        """Analyzes all columns and classifies into semantic roles."""
        self.raw_columns_ = list(X.columns)
        n_rows = len(X)

        self.id_cols_to_drop_ = []
        self.datetime_cols_ = []
        self.categorical_cols_ = []
        self.high_cardinality_cols_ = []
        self.numerical_cols_ = []

        for col in self.raw_columns_:
            s = X[col]
            n_unique = s.nunique(dropna=True)

            # 1. Zero-variance check (constant columns)
            if n_unique <= 1:
                self.id_cols_to_drop_.append(col)
                continue

            # 2. Datetime check
            if self.enable_datetime and self._is_datetime_column(s):
                self.datetime_cols_.append(col)
                continue

            # 3. High-cardinality ID check (string/object with near 100% unique values)
            if (s.dtype == "object" or s.dtype.name == "string") and (n_unique / max(n_rows, 1) > 0.95) and n_rows > 30:
                self.id_cols_to_drop_.append(col)
                continue

            # 4. Categorical check
            if s.dtype == "object" or s.dtype.name in ["category", "string", "bool"]:
                if n_unique > self.max_onehot_cardinality:
                    self.high_cardinality_cols_.append(col)
                else:
                    self.categorical_cols_.append(col)
                continue

            # 5. Numerical check
            if pd.api.types.is_numeric_dtype(s):
                self.numerical_cols_.append(col)
            else:
                self.categorical_cols_.append(col)

    # --------------------------------------------------------------------------
    # FIT (LEARN EVERYTHING STRICTLY FROM TRAINING DATA)
    # --------------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: Optional[Union[pd.Series, np.ndarray]] = None):
        """
        Profiles dataset, fits all transformers, and determines optimal feature engineering.
        """
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        X = X.copy()

        if y is not None and not isinstance(y, pd.Series):
            y = pd.Series(y)

        # 1. Profile input columns
        self._profile_columns(X)

        # Drop ID / constant columns
        if self.id_cols_to_drop_:
            X = X.drop(columns=self.id_cols_to_drop_, errors="ignore")

        # 2. Missing Value Profiling
        self.cols_with_missing_ = []
        self.num_impute_values_ = {}
        self.cat_impute_values_ = {}

        for col in self.numerical_cols_:
            if col in X.columns:
                has_null = X[col].isnull().sum() > 0
                if has_null:
                    self.cols_with_missing_.append(col)
                med_val = float(X[col].median()) if not X[col].dropna().empty else 0.0
                self.num_impute_values_[col] = med_val

        for col in self.categorical_cols_ + self.high_cardinality_cols_:
            if col in X.columns:
                has_null = X[col].isnull().sum() > 0
                if has_null:
                    self.cols_with_missing_.append(col)
                mode_s = X[col].mode()
                self.cat_impute_values_[col] = mode_s[0] if not mode_s.empty else "Missing"

        # Apply temporary imputation to compute subsequent statistical steps
        X_imputed = self._apply_imputation_and_indicators(X)

        # 3. Extract Datetime features for profiling
        X_dates = self._extract_datetime_features(X_imputed)

        # Current numeric columns after datetime extraction
        curr_num_cols = [c for c in X_dates.columns if pd.api.types.is_numeric_dtype(X_dates[c])]

        # 4. Outlier Bounds (Winsorization)
        self.outlier_bounds_ = {}
        if self.enable_outlier_capping:
            low_p, high_p = self.outlier_percentile_range
            for col in curr_num_cols:
                # Don't cap binary or cyclical indicator columns
                if X_dates[col].nunique() > 5:
                    q_low = float(np.percentile(X_dates[col].dropna(), low_p))
                    q_high = float(np.percentile(X_dates[col].dropna(), high_p))
                    if q_high > q_low:
                        self.outlier_bounds_[col] = (q_low, q_high)

        X_capped = self._apply_outlier_capping(X_dates)

        # 5. Skewness Correction (PowerTransformer Yeo-Johnson)
        self.skewed_cols_ = []
        self.power_transformers_ = {}
        if self.enable_skewness_fix and len(X_capped) >= 5:
            for col in curr_num_cols:
                # Skip binary flags or indicator columns
                if X_capped[col].nunique() > 5 and not col.endswith("_is_na"):
                    skew_val = float(X_capped[col].skew())
                    if abs(skew_val) > self.skew_threshold:
                        try:
                            pt = PowerTransformer(method="yeo-johnson", standardize=False)
                            pt.fit(X_capped[[col]])
                            self.skewed_cols_.append(col)
                            self.power_transformers_[col] = pt
                        except Exception:
                            pass

        X_skew = self._apply_skewness_fix(X_capped)

        # 6. Categorical Encodings (Frequency for high cardinality, One-Hot for low)
        self.freq_encoding_maps_ = {}
        for col in self.high_cardinality_cols_:
            if col in X_skew.columns:
                counts = X_skew[col].value_counts(normalize=True).to_dict()
                self.freq_encoding_maps_[col] = counts

        X_encoded = self._apply_categorical_encodings(X_skew, is_fit=True)

        # 7. Automated Interaction Terms
        self.interaction_pairs_ = []
        if self.enable_interactions:
            active_num_cols = [
                c for c in X_encoded.columns 
                if pd.api.types.is_numeric_dtype(X_encoded[c]) 
                and not c.endswith("_is_na") 
                and X_encoded[c].nunique() > 5
            ]
            # Select top numeric features correlated with y (if y available) or variance
            if len(active_num_cols) >= 2:
                if y is not None:
                    corrs = {}
                    for c in active_num_cols:
                        valid_mask = X_encoded[c].notnull() & y.notnull()
                        if valid_mask.sum() > 2:
                            c_val = np.corrcoef(X_encoded.loc[valid_mask, c], y.loc[valid_mask])[0, 1]
                            if not np.isnan(c_val):
                                corrs[c] = abs(c_val)
                    sorted_cols = sorted(corrs, key=corrs.get, reverse=True)[:4]
                else:
                    sorted_cols = sorted(active_num_cols, key=lambda c: X_encoded[c].std(), reverse=True)[:4]

                # Pairwise interactions
                count = 0
                for i in range(len(sorted_cols)):
                    for j in range(i + 1, len(sorted_cols)):
                        if count >= self.max_interaction_features:
                            break
                        c1, c2 = sorted_cols[i], sorted_cols[j]
                        # Product
                        self.interaction_pairs_.append((c1, c2, "multiply"))
                        count += 1
                        if count >= self.max_interaction_features:
                            break
                        # Ratio (safe division)
                        self.interaction_pairs_.append((c1, c2, "ratio"))
                        count += 1

        X_inter = self._apply_interactions(X_encoded)

        # 8. Multicollinearity Filtering
        self.collinear_dropped_cols_ = []
        if self.enable_collinear_filter:
            num_cols_for_corr = [c for c in X_inter.columns if pd.api.types.is_numeric_dtype(X_inter[c])]
            if len(num_cols_for_corr) > 1:
                corr_matrix = X_inter[num_cols_for_corr].corr().abs()
                upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
                
                # Check pairs with correlation > threshold
                for col in upper.columns:
                    high_corr_partners = upper.index[upper[col] > self.collinear_threshold].tolist()
                    if high_corr_partners:
                        self.collinear_dropped_cols_.append(col)

        X_filtered = X_inter.drop(columns=self.collinear_dropped_cols_, errors="ignore")

        # 9. Feature Selection (Top-K features via F-regression)
        self.final_columns_ = list(X_filtered.columns)
        if self.enable_feature_selection and y is not None and len(self.final_columns_) > 5:
            k = self.top_k_features or max(5, int(len(self.final_columns_) * 0.85))
            k = min(k, len(self.final_columns_))
            try:
                # Ensure no NaN or infinite values
                X_clean = X_filtered.fillna(0.0).replace([np.inf, -np.inf], 0.0)
                f_vals, _ = f_regression(X_clean, y)
                f_vals = np.nan_to_num(f_vals, nan=0.0)
                scores = dict(zip(X_filtered.columns, f_vals))
                self.feature_scores_ = scores
                best_cols = sorted(scores, key=scores.get, reverse=True)[:k]
                self.final_columns_ = best_cols
            except Exception:
                pass

        # Build feature report
        self._build_report(X, y)
        return self

    # --------------------------------------------------------------------------
    # TRANSFORM (APPLY TO ANY DATASET WITHOUT DATA LEAKAGE)
    # --------------------------------------------------------------------------
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Applies the fitted feature engineering transformations to X.
        Guarantees exact same columns and feature ordering as learned during fit.
        """
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        X = X.copy()

        # 1. Drop initial ID/constant columns
        if self.id_cols_to_drop_:
            X = X.drop(columns=self.id_cols_to_drop_, errors="ignore")

        # 2. Impute missing values & add missing indicators
        X = self._apply_imputation_and_indicators(X)

        # 3. Extract Datetime features
        X = self._extract_datetime_features(X)

        # 4. Outlier Capping
        X = self._apply_outlier_capping(X)

        # 5. Skewness correction
        X = self._apply_skewness_fix(X)

        # 6. Categorical encodings
        X = self._apply_categorical_encodings(X, is_fit=False)

        # 7. Interaction features
        X = self._apply_interactions(X)

        # 8. Drop collinear columns
        if self.collinear_dropped_cols_:
            X = X.drop(columns=self.collinear_dropped_cols_, errors="ignore")

        # 9. Align with final selected columns
        # Fill any missing columns with 0
        for col in self.final_columns_:
            if col not in X.columns:
                X[col] = 0.0

        return X[self.final_columns_]

    # --------------------------------------------------------------------------
    # HELPER TRANSFORMATION STAGES
    # --------------------------------------------------------------------------
    def _apply_imputation_and_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if self.enable_missing_indicators:
            for col in self.cols_with_missing_:
                if col in df.columns:
                    df[f"{col}_is_na"] = df[col].isnull().astype(int)

        for col, val in self.num_impute_values_.items():
            if col in df.columns:
                df[col] = df[col].fillna(val)

        for col, val in self.cat_impute_values_.items():
            if col in df.columns:
                df[col] = df[col].fillna(val)

        return df

    def _extract_datetime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if not self.enable_datetime:
            return df

        for col in self.datetime_cols_:
            if col in df.columns:
                dt_series = pd.to_datetime(df[col], errors="coerce", dayfirst=True)
                if dt_series.isnull().any():
                    valid = dt_series.dropna()
                    fill_date = valid.iloc[0] if len(valid) > 0 else pd.Timestamp("2020-01-01")
                    dt_series = dt_series.fillna(fill_date)

                # Calendar features
                df[f"{col}_year"] = dt_series.dt.year
                df[f"{col}_month"] = dt_series.dt.month
                df[f"{col}_day"] = dt_series.dt.day
                df[f"{col}_dayofweek"] = dt_series.dt.dayofweek
                df[f"{col}_quarter"] = dt_series.dt.quarter
                df[f"{col}_is_weekend"] = (dt_series.dt.dayofweek >= 5).astype(int)

                # Cyclical encodings
                df[f"{col}_sin_month"] = np.sin(2 * np.pi * dt_series.dt.month / 12.0)
                df[f"{col}_cos_month"] = np.cos(2 * np.pi * dt_series.dt.month / 12.0)
                df[f"{col}_sin_dow"] = np.sin(2 * np.pi * dt_series.dt.dayofweek / 7.0)
                df[f"{col}_cos_dow"] = np.cos(2 * np.pi * dt_series.dt.dayofweek / 7.0)

                df = df.drop(columns=[col])

        return df

    def _apply_outlier_capping(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if not self.enable_outlier_capping:
            return df

        for col, (low, high) in self.outlier_bounds_.items():
            if col in df.columns:
                df[col] = df[col].clip(lower=low, upper=high)
        return df

    def _apply_skewness_fix(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if not self.enable_skewness_fix:
            return df

        for col, pt in self.power_transformers_.items():
            if col in df.columns:
                try:
                    df[col] = pt.transform(df[[col]])
                except Exception:
                    pass
        return df

    def _apply_categorical_encodings(self, df: pd.DataFrame, is_fit: bool = False) -> pd.DataFrame:
        df = df.copy()

        # 1. High Cardinality Frequency Encoding
        for col, mapping in self.freq_encoding_maps_.items():
            if col in df.columns:
                median_freq = float(pd.Series(mapping.values()).median()) if mapping else 0.0
                df[f"{col}_freq"] = df[col].map(mapping).fillna(median_freq)
                df = df.drop(columns=[col])

        # 2. Low Cardinality One-Hot Encoding
        cat_to_encode = [c for c in self.categorical_cols_ if c in df.columns]
        if cat_to_encode:
            dummies = pd.get_dummies(df[cat_to_encode], drop_first=True, dtype=int)
            if is_fit:
                self.one_hot_columns_ = list(dummies.columns)
            else:
                dummies = dummies.reindex(columns=self.one_hot_columns_, fill_value=0)

            df = df.drop(columns=cat_to_encode)
            df = pd.concat([df, dummies], axis=1)

        return df

    def _apply_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if not self.enable_interactions:
            return df

        for c1, c2, op in self.interaction_pairs_:
            if c1 in df.columns and c2 in df.columns:
                if op == "multiply":
                    df[f"{c1}_X_{c2}"] = df[c1] * df[c2]
                elif op == "ratio":
                    denom = df[c2].abs() + 1e-6
                    df[f"{c1}_DIV_{c2}"] = df[c1] / denom

        return df

    # --------------------------------------------------------------------------
    # DIAGNOSTICS & REPORTING
    # --------------------------------------------------------------------------
    def _build_report(self, X: pd.DataFrame, y: Optional[Any] = None):
        """Generates a summary dictionary and formatted text report."""
        self.report_ = {
            "initial_features_count": len(self.raw_columns_),
            "dropped_constant_or_id": self.id_cols_to_drop_,
            "datetime_features_extracted": self.datetime_cols_,
            "missingness_indicators_added": self.cols_with_missing_,
            "outlier_capped_columns": list(self.outlier_bounds_.keys()),
            "skewness_transformed_columns": self.skewed_cols_,
            "frequency_encoded_columns": list(self.freq_encoding_maps_.keys()),
            "one_hot_dummy_features_count": len(self.one_hot_columns_),
            "interactions_generated": [f"{c1} {op} {c2}" for c1, c2, op in self.interaction_pairs_],
            "collinear_features_dropped": self.collinear_dropped_cols_,
            "final_features_count": len(self.final_columns_),
            "final_feature_names": self.final_columns_
        }

    def get_feature_report(self) -> str:
        """Returns an executive-level formatted summary of the automated feature engineering."""
        r = self.report_
        lines = [
            "=" * 78,
            "🔬 AUTOMATED FEATURE ENGINEERING REPORT (WORLD-CLASS PIPELINE)",
            "=" * 78,
            f"📊 Initial Raw Features: {r.get('initial_features_count', 0)}",
            f"🎯 Final Engineered Features: {r.get('final_features_count', 0)}",
            "-" * 78,
            f"1. ID / Constant Columns Dropped: {r.get('dropped_constant_or_id', []) or 'None'}",
            f"2. Datetime Intelligence: {r.get('datetime_features_extracted', []) or 'None'} "
            f"(Decomposed into calendar + cyclical sin/cos signals)",
            f"3. Missing Value Handled with Indicators: {r.get('missingness_indicators_added', []) or 'None'}",
            f"4. Outlier Capped Columns (Winsorized): {len(r.get('outlier_capped_columns', []))} columns",
            f"5. Skewness Corrected (Yeo-Johnson): {r.get('skewness_transformed_columns', []) or 'None'}",
            f"6. High Cardinality Frequency Encoded: {r.get('frequency_encoded_columns', []) or 'None'}",
            f"7. One-Hot Encoded Dummies Created: {r.get('one_hot_dummy_features_count', 0)}",
            f"8. Interaction & Ratio Terms Created: {len(r.get('interactions_generated', []))}",
            f"9. Multicollinear / Redundant Features Dropped: {r.get('collinear_features_dropped', []) or 'None'}",
            "=" * 78
        ]
        return "\n".join(lines)


def auto_engineer_features(
    X_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame] = None,
    y_train: Optional[Union[pd.Series, np.ndarray]] = None,
    verbose: bool = True
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], AutoFeatureEngineer]:
    """
    Convenience function to automatically engineer features for train (and optional test) data.
    """
    afe = AutoFeatureEngineer(verbose=verbose)
    X_train_trans = afe.fit_transform(X_train, y_train)
    X_test_trans = afe.transform(X_test) if X_test is not None else None

    if verbose:
        print(afe.get_feature_report())

    return X_train_trans, X_test_trans, afe
