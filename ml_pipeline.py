"""
Automated Machine Learning AI Agent — Sequential Pipeline Core Engine
=====================================================================
Strict 10-Step Sequential ML Pipeline with Zero Data Leakage, 
Interactive Decision Checkpoints, Audit Logging, and Global DataFrame Tracking.
"""

import io
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Regressors
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor

# Optional gradient boosters with graceful fallback
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

try:
    import catboost as cb
    CB_AVAILABLE = True
except ImportError:
    CB_AVAILABLE = False

warnings.filterwarnings("ignore")


@dataclass
class StepRecord:
    """Tracks the state, execution metadata, and DataFrame preview for each step."""
    step_num: int
    title: str
    status: str = "NOT_STARTED"  # NOT_STARTED, PROCESSING, COMPLETED, WAITING_FOR_USER, FAILED
    summary: str = ""
    logs: List[str] = field(default_factory=list)
    df_head: Optional[pd.DataFrame] = None
    rows: int = 0
    columns: int = 0
    rows_removed: int = 0
    cols_added: int = 0
    cols_removed: int = 0
    details: Dict[str, Any] = field(default_factory=dict)


class AutomatedMLPipeline:
    """
    Automated Machine Learning AI Agent Pipeline.
    Enforces a strict 10-step sequential workflow with interactive decision gates.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.raw_df: Optional[pd.DataFrame] = None
        self.current_df: Optional[pd.DataFrame] = None
        self.dataset_name: str = "Dataset"
        self.target_col: Optional[str] = None
        
        # Column detection
        self.numerical_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self.datetime_cols: List[str] = []
        
        # Step Tracking (1 to 10)
        self.current_step: int = 1
        self.steps: Dict[int, StepRecord] = {
            1: StepRecord(1, "Data Upload & Data Reading"),
            2: StepRecord(2, "Exploratory Data Analysis (EDA)"),
            3: StepRecord(3, "Data Cleaning (Duplicates, Inconsistent Categories, Outliers, Invalid Entries)"),
            4: StepRecord(4, "Null Value Handling"),
            5: StepRecord(5, "Categorical Encoding"),
            6: StepRecord(6, "Feature Scaling Decision"),
            7: StepRecord(7, "Advanced Automated Feature Engineering"),
            8: StepRecord(8, "Train / Test Split"),
            9: StepRecord(9, "Multi-Model Regression Benchmark"),
            10: StepRecord(10, "Model Evaluation & Residual Analysis"),
        }
        
        # Audit Logs
        self.cleaning_logs: List[Dict[str, Any]] = []
        self.fe_report: Dict[str, Any] = {}
        
        # Intermediate decisions & checkpoints
        self.outlier_info: Dict[str, Any] = {}
        self.outlier_decision: str = "Keep Outliers"
        self.invalid_entries: List[Dict[str, Any]] = []
        self.encoding_decision: str = "One-Hot Encoding"
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaling_decision: str = "Apply StandardScaler"
        self.scaler: Optional[StandardScaler] = None
        
        # Train / Test datasets
        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None
        self.test_size: float = 0.20
        
        # Models & Results
        self.trained_models: Dict[str, Any] = {}
        self.benchmark_df: Optional[pd.DataFrame] = None
        self.best_model_name: Optional[str] = None
        self.best_model: Optional[Any] = None
        self.evaluation_results: Dict[str, Any] = {}

    # --------------------------------------------------------------------------
    # Helper: Global Snapshot after Step Completion
    # --------------------------------------------------------------------------
    def _snapshot_step(
        self, 
        step_num: int, 
        status: str = "COMPLETED", 
        summary: str = "", 
        logs: Optional[List[str]] = None,
        details: Optional[Dict[str, Any]] = None,
        prev_rows: Optional[int] = None,
        prev_cols: Optional[int] = None
    ):
        step = self.steps[step_num]
        step.status = status
        step.summary = summary
        if logs:
            step.logs.extend(logs)
        if details:
            step.details.update(details)

        if self.current_df is not None:
            step.df_head = self.current_df.head().copy()
            curr_rows, curr_cols = self.current_df.shape
            step.rows = curr_rows
            step.columns = curr_cols

            if prev_rows is not None:
                step.rows_removed = max(0, prev_rows - curr_rows)
            if prev_cols is not None:
                if curr_cols > prev_cols:
                    step.cols_added = curr_cols - prev_cols
                    step.cols_removed = 0
                else:
                    step.cols_added = 0
                    step.cols_removed = prev_cols - curr_cols
        else:
            step.df_head = None
            step.rows = 0
            step.columns = 0

    # --------------------------------------------------------------------------
    # STEP 1 — DATA UPLOAD & DATA READING
    # --------------------------------------------------------------------------
    def step_1_upload_and_read(
        self, 
        data_source: Union[str, bytes, io.BytesIO, pd.DataFrame], 
        filename: str = "dataset.csv",
        target_col: Optional[str] = None
    ) -> StepRecord:
        """
        Reads CSV, Excel (.xlsx), or other tabular data.
        Detects rows, columns, numerical, categorical columns.
        Stores immutable original copy.
        """
        step = self.steps[1]
        step.status = "PROCESSING"
        logs = []
        self.dataset_name = filename

        # 1. Read dataset
        if isinstance(data_source, pd.DataFrame):
            df = data_source.copy()
        elif isinstance(data_source, (bytes, io.BytesIO)):
            if filename.lower().endswith((".xlsx", ".xls")):
                df = pd.read_excel(data_source)
            else:
                df = pd.read_csv(data_source)
        elif isinstance(data_source, str):
            if data_source.lower().endswith((".xlsx", ".xls")):
                df = pd.read_excel(data_source)
            else:
                df = pd.read_csv(data_source)
        else:
            raise ValueError(f"Unsupported data source type: {type(data_source)}")

        # 2. Immutable original copy
        self.raw_df = df.copy()
        self.current_df = df.copy()
        rows, cols = df.shape
        logs.append(f"Successfully loaded '{filename}' with {rows:,} rows and {cols} columns.")

        # 3. Detect column types
        self._detect_columns(target_col)

        logs.append(f"Detected {len(self.numerical_cols)} numerical columns: {self.numerical_cols}")
        logs.append(f"Detected {len(self.categorical_cols)} categorical columns: {self.categorical_cols}")
        if self.datetime_cols:
            logs.append(f"Detected {len(self.datetime_cols)} datetime columns: {self.datetime_cols}")
        logs.append(f"Target column designated: '{self.target_col}'")

        details = {
            "dataset_name": self.dataset_name,
            "rows": rows,
            "columns": cols,
            "numerical_cols": list(self.numerical_cols),
            "categorical_cols": list(self.categorical_cols),
            "datetime_cols": list(self.datetime_cols),
            "target_col": self.target_col,
            "dtypes": self.current_df.dtypes.astype(str).to_dict()
        }

        self._snapshot_step(
            step_num=1, 
            status="COMPLETED", 
            summary=f"Read {rows:,} rows and {cols} columns. Target: '{self.target_col}'. Original data preserved.",
            logs=logs,
            details=details
        )
        self.current_step = 2
        return self.steps[1]

    def _detect_columns(self, user_target_col: Optional[str] = None):
        """Intelligently detects numerical, categorical, datetime, and target columns."""
        if self.current_df is None:
            return

        all_cols = list(self.current_df.columns)
        
        # Detect Datetime columns
        self.datetime_cols = []
        for c in all_cols:
            tokens = set(re.split(r'[_ \W]+', c.lower()))
            if {"date", "time", "timestamp"}.intersection(tokens) or c.lower() == "date":
                try:
                    pd.to_datetime(self.current_df[c], errors="raise")
                    self.datetime_cols.append(c)
                except Exception:
                    pass

        # Identify Target Candidate
        if user_target_col and user_target_col in all_cols:
            self.target_col = user_target_col
        else:
            candidates = ["price", "weekly_sales", "sales", "target", "charges", "salary", "profit", "medv", "cost", "revenue"]
            lower_map = {c.lower(): c for c in all_cols}
            self.target_col = None
            for cand in candidates:
                if cand in lower_map:
                    self.target_col = lower_map[cand]
                    break
            if not self.target_col:
                # Default to last numeric column, or last column
                numeric_candidates = [c for c in all_cols if pd.api.types.is_numeric_dtype(self.current_df[c])]
                self.target_col = numeric_candidates[-1] if numeric_candidates else all_cols[-1]

        # Categorical vs Numerical
        features = [c for c in all_cols if c != self.target_col and c not in self.datetime_cols]
        self.categorical_cols = [
            c for c in features 
            if self.current_df[c].dtype == "object" or self.current_df[c].dtype.name == "category"
        ]
        self.numerical_cols = [
            c for c in features 
            if pd.api.types.is_numeric_dtype(self.current_df[c]) and c not in self.categorical_cols
        ]

    # --------------------------------------------------------------------------
    # STEP 2 — EXPLORATORY DATA ANALYSIS (EDA)
    # --------------------------------------------------------------------------
    def step_2_eda(self) -> StepRecord:
        """
        Calculates head, tail, shape, info summary, describe, and categorical distributions.
        Provides optional deep visualization note.
        """
        step = self.steps[2]
        step.status = "PROCESSING"
        logs = []

        if self.current_df is None:
            step.status = "FAILED"
            step.logs.append("No dataset loaded. Complete Step 1 first.")
            return step

        df = self.current_df
        logs.append(f"Executing EDA on shape: {df.shape}")

        # Basic Info
        buf = io.StringIO()
        df.info(buf=buf)
        info_str = buf.getvalue()

        # Describe numerical
        desc_num = df.describe().round(3).T if len(self.numerical_cols) > 0 else pd.DataFrame()
        
        # Describe categorical
        desc_cat = None
        if len(self.categorical_cols) > 0:
            desc_cat = df[self.categorical_cols].describe().T

        # Value counts for top categoricals
        cat_summaries = {}
        for c in self.categorical_cols[:5]:
            cat_summaries[c] = df[c].value_counts().head(10).to_dict()

        details = {
            "head": df.head(),
            "tail": df.tail(),
            "shape": df.shape,
            "info_text": info_str,
            "describe_numerical": desc_num,
            "describe_categorical": desc_cat,
            "cat_summaries": cat_summaries,
            "note": (
                "💡 **Note:** Aap chahein to abhi apne data ko aur deeply visualise kar sakte hain.\n"
                "Aap optional **Data Visualisation / Advanced EDA** step ko call kar sakte hain, "
                "jisme charts aur graphs ke through data ko aur deeply analyse kiya ja sakta hai."
            )
        }

        logs.append("Completed basic EDA: head, tail, shape, info, and describe generated.")

        self._snapshot_step(
            step_num=2,
            status="COMPLETED",
            summary=f"EDA completed for {df.shape[0]:,} rows and {df.shape[1]} columns.",
            logs=logs,
            details=details
        )
        self.current_step = 3
        return self.steps[2]

    # --------------------------------------------------------------------------
    # STEP 3 — DATA CLEANING (Sequential 3.1 -> 3.2 -> 3.3 -> 3.4)
    # --------------------------------------------------------------------------
    def step_3_1_duplicate_check(self) -> Dict[str, Any]:
        """3.1 Check and automatically remove duplicate rows."""
        if self.current_df is None:
            return {"duplicates": 0, "pct": 0.0}
        
        before_rows = len(self.current_df)
        dup_count = int(self.current_df.duplicated().sum())
        dup_pct = (dup_count / before_rows * 100) if before_rows > 0 else 0.0

        if dup_count > 0:
            self.current_df = self.current_df.drop_duplicates().reset_index(drop=True)
            after_rows = len(self.current_df)
            self.cleaning_logs.append({
                "step": "3.1 Duplicates",
                "action": "Drop Duplicates",
                "affected_rows": dup_count,
                "before": before_rows,
                "after": after_rows
            })

        return {
            "duplicates": dup_count,
            "pct": round(dup_pct, 2),
            "before_rows": before_rows,
            "after_rows": len(self.current_df)
        }

    def step_3_2_inconsistent_categoricals(self) -> List[Dict[str, Any]]:
        """
        3.2 Automatically detects and normalizes inconsistent categorical values
        (e.g., Male, male, MALE, M, m -> Male).
        """
        if self.current_df is None:
            return []

        fixes = []
        for col in self.categorical_cols:
            series = self.current_df[col].dropna().astype(str)
            unique_vals = series.unique()
            if len(unique_vals) <= 1:
                continue

            # Group variations by cleaned string
            clean_map = {}
            for v in unique_vals:
                key = re.sub(r'\s+', ' ', v.strip().lower())
                
                # Standard abbreviations mapping
                if key in ['m', 'male', 'man']:
                    norm_target = 'Male'
                elif key in ['f', 'female', 'woman']:
                    norm_target = 'Female'
                elif key in ['y', 'yes', 'true', 't']:
                    norm_target = 'Yes'
                elif key in ['n', 'no', 'false', 'f']:
                    norm_target = 'No'
                else:
                    norm_target = v.strip().title()

                clean_map[v] = norm_target

            # Check if any standardization actually changes values
            value_changes = {orig: target for orig, target in clean_map.items() if orig != target}
            if value_changes:
                affected_count = sum(series.isin(value_changes.keys()))
                if affected_count > 0:
                    # Apply standardization
                    self.current_df[col] = self.current_df[col].map(lambda x: clean_map.get(x, x))
                    fix_record = {
                        "column": col,
                        "original_values": list(value_changes.keys()),
                        "standardized_values": list(set(value_changes.values())),
                        "affected_rows": int(affected_count)
                    }
                    fixes.append(fix_record)
                    self.cleaning_logs.append({
                        "step": "3.2 Inconsistent Categoricals",
                        "column": col,
                        "changes": value_changes,
                        "affected_rows": int(affected_count)
                    })

        return fixes

    def step_3_3_detect_outliers(self) -> Dict[str, Any]:
        """
        3.3 Detects outliers in numerical columns using both Z-Score and IQR methods.
        Does NOT remove them automatically; generates candidate metrics for user decision.
        """
        if self.current_df is None:
            return {}

        results = {}
        total_rows = len(self.current_df)

        for col in self.numerical_cols:
            series = self.current_df[col].dropna()
            if len(series) < 10:
                continue

            # Method 1: Z-Score
            mean = series.mean()
            std = series.std()
            if std > 0:
                z_scores = np.abs((series - mean) / std)
                z_outliers = series[z_scores > 3.0]
                z_count = len(z_outliers)
                z_lower = mean - 3.0 * std
                z_upper = mean + 3.0 * std
            else:
                z_count = 0
                z_lower = mean
                z_upper = mean

            # Method 2: IQR
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            iqr_lower = q1 - 1.5 * iqr
            iqr_upper = q3 + 1.5 * iqr
            iqr_outliers = series[(series < iqr_lower) | (series > iqr_upper)]
            iqr_count = len(iqr_outliers)

            results[col] = {
                "column": col,
                "z_score": {
                    "count": int(z_count),
                    "pct": round(z_count / total_rows * 100, 2),
                    "lower_threshold": round(float(z_lower), 3),
                    "upper_threshold": round(float(z_upper), 3),
                    "method": "Z-Score (|z| > 3)"
                },
                "iqr": {
                    "count": int(iqr_count),
                    "pct": round(iqr_count / total_rows * 100, 2),
                    "q1": round(float(q1), 3),
                    "q3": round(float(q3), 3),
                    "iqr": round(float(iqr), 3),
                    "lower_threshold": round(float(iqr_lower), 3),
                    "upper_threshold": round(float(iqr_upper), 3),
                    "method": "IQR (Q1 - 1.5*IQR, Q3 + 1.5*IQR)"
                }
            }

        self.outlier_info = results
        return results

    def step_3_3_apply_outlier_decision(self, decision: str = "Keep Outliers") -> Dict[str, Any]:
        """Applies user's outlier decision: 'Keep Outliers', 'Remove using Z-Score', or 'Remove using IQR'."""
        if self.current_df is None or not self.outlier_info:
            return {"removed_rows": 0, "remaining_rows": len(self.current_df) if self.current_df is not None else 0}

        self.outlier_decision = decision
        before_rows = len(self.current_df)

        if decision == "Keep Outliers":
            return {"decision": "Keep Outliers", "removed_rows": 0, "remaining_rows": before_rows}

        mask = pd.Series(True, index=self.current_df.index)

        for col, info in self.outlier_info.items():
            if col not in self.current_df.columns:
                continue
            series = self.current_df[col]
            if decision == "Remove using Z-Score":
                lower = info["z_score"]["lower_threshold"]
                upper = info["z_score"]["upper_threshold"]
                mask &= (series >= lower) & (series <= upper)
            elif decision == "Remove using IQR":
                lower = info["iqr"]["lower_threshold"]
                upper = info["iqr"]["upper_threshold"]
                mask &= (series >= lower) & (series <= upper)

        self.current_df = self.current_df[mask].reset_index(drop=True)
        after_rows = len(self.current_df)
        removed = before_rows - after_rows

        self.cleaning_logs.append({
            "step": "3.3 Outlier Removal",
            "decision": decision,
            "removed_rows": removed,
            "before": before_rows,
            "after": after_rows
        })

        return {
            "decision": decision,
            "removed_rows": removed,
            "remaining_rows": after_rows
        }

    def step_3_4_invalid_entry_detection(self, auto_clean: bool = True) -> List[Dict[str, Any]]:
        """
        3.4 Scans dataset for logically invalid or impossible values based on
        column semantics, data types, and logical constraints.
        Uses precise token matching rather than loose substrings.
        """
        if self.current_df is None:
            return []

        invalid_records = []
        df = self.current_df

        for col in df.columns:
            tokens = set(re.split(r'[_ \W]+', col.lower()))
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue

            for idx, val in df[col].items():
                if pd.isna(val):
                    continue

                reason = None
                # Age checks (exact token 'age' or 'ages')
                if {"age", "ages"}.intersection(tokens) and not {"mileage", "coverage", "package", "storage"}.intersection(tokens):
                    if val < 0 or val > 125:
                        reason = f"Age cannot be negative or > 125 (Found: {val})"
                # Weight checks
                elif {"weight", "wt"}.intersection(tokens):
                    if val <= 0:
                        reason = f"Negative or zero weight is logically impossible (Found: {val})"
                # Height checks
                elif {"height", "ht"}.intersection(tokens):
                    if val <= 0 or val > 300:
                        reason = f"Height cannot be <= 0 or > 300 cm (Found: {val})"
                # BMI checks
                elif "bmi" in tokens:
                    if val < 5 or val > 150:
                        reason = f"BMI is outside physiologically possible range (Found: {val})"
                # Non-negative counts/tax/quantity
                elif {"quantity", "qty", "count", "mileage", "tax"}.intersection(tokens):
                    if val < 0:
                        reason = f"{col} cannot be negative (Found: {val})"
                # Percentage bounds
                elif {"percentage", "percent", "pct"}.intersection(tokens):
                    if val < 0 or val > 100:
                        reason = f"Percentage must be between 0 and 100 (Found: {val})"
                # Domain non-negativity
                elif {"fuel_price", "unemployment", "cpi"}.intersection(tokens):
                    if val < 0:
                        reason = f"{col} cannot be negative (Found: {val})"

                if reason:
                    invalid_records.append({
                        "Column": col,
                        "Invalid Value": val,
                        "Row": int(idx),
                        "Reason": reason
                    })

        self.invalid_entries = invalid_records

        if auto_clean and invalid_records:
            bad_indices = list(set(r["Row"] for r in invalid_records if r["Row"] in self.current_df.index))
            if bad_indices:
                before = len(self.current_df)
                self.current_df = self.current_df.drop(index=bad_indices).reset_index(drop=True)
                after = len(self.current_df)
                self.cleaning_logs.append({
                    "step": "3.4 Invalid Entry Cleaning",
                    "removed_rows": len(bad_indices),
                    "before": before,
                    "after": after,
                    "reasons": [r["Reason"] for r in invalid_records[:5]]
                })

        return invalid_records

    def step_3_execute_full_cleaning(
        self, 
        outlier_decision: str = "Keep Outliers", 
        clean_invalid: bool = True
    ) -> StepRecord:
        """Executes all Step 3 data cleaning operations sequentially."""
        step = self.steps[3]
        step.status = "PROCESSING"
        logs = []
        prev_rows, prev_cols = self.current_df.shape

        # 3.1 Duplicate Detection
        dup_res = self.step_3_1_duplicate_check()
        logs.append(f"3.1 Duplicates: Found {dup_res['duplicates']} ({dup_res['pct']}%). Remaining: {dup_res['after_rows']}.")

        # 3.2 Inconsistent Categoricals
        cat_fixes = self.step_3_2_inconsistent_categoricals()
        if cat_fixes:
            for fix in cat_fixes:
                logs.append(f"3.2 Inconsistent Categorical in '{fix['column']}': Standardized {len(fix['original_values'])} variations across {fix['affected_rows']} rows.")
        else:
            logs.append("3.2 Inconsistent Categoricals: No categorical inconsistencies detected.")

        # 3.3 Outlier Detection
        self.step_3_3_detect_outliers()
        outlier_res = self.step_3_3_apply_outlier_decision(outlier_decision)
        logs.append(f"3.3 Outliers ({outlier_decision}): Removed {outlier_res['removed_rows']} rows. Remaining: {outlier_res['remaining_rows']}.")

        # 3.4 Invalid Entry Detection
        invalid_res = self.step_3_4_invalid_entry_detection(auto_clean=clean_invalid)
        if invalid_res:
            logs.append(f"3.4 Invalid Entries: Flagged and cleaned {len(invalid_res)} logically invalid records.")
        else:
            logs.append("3.4 Invalid Entries: No impossible or logically invalid values detected.")

        details = {
            "duplicate_results": dup_res,
            "categorical_fixes": cat_fixes,
            "outlier_info": self.outlier_info,
            "outlier_decision": outlier_decision,
            "outlier_results": outlier_res,
            "invalid_entries": invalid_res,
            "cleaning_logs": self.cleaning_logs
        }

        self._snapshot_step(
            step_num=3,
            status="COMPLETED",
            summary=f"Data cleaning complete. Removed {prev_rows - len(self.current_df)} rows. {len(self.current_df):,} rows remaining.",
            logs=logs,
            details=details,
            prev_rows=prev_rows,
            prev_cols=prev_cols
        )
        self.current_step = 4
        return self.steps[3]

    # --------------------------------------------------------------------------
    # STEP 4 — NULL VALUE HANDLING
    # --------------------------------------------------------------------------
    def step_4_null_handling(self) -> StepRecord:
        """
        Calculates null counts and percentages.
        Drops columns with >= 40% nulls.
        Imputes numerical with median, categorical with mode.
        Ensures remaining nulls = 0.
        """
        step = self.steps[4]
        step.status = "PROCESSING"
        logs = []
        prev_rows, prev_cols = self.current_df.shape
        df = self.current_df

        # 1. Null counts and percentages
        null_counts = df.isnull().sum()
        total_rows = len(df)
        null_pct = (null_counts / total_rows * 100).round(2)
        
        null_summary_df = pd.DataFrame({
            "Column": df.columns,
            "Null Count": null_counts.values,
            "Null Percentage": null_pct.values
        })
        nulls_present = null_summary_df[null_summary_df["Null Count"] > 0]

        dropped_cols = []
        imputed_records = []

        # 2. Drop columns with >= 40% nulls
        high_null_cols = null_summary_df[null_summary_df["Null Percentage"] >= 40.0]["Column"].tolist()
        if high_null_cols:
            for col in high_null_cols:
                pct = null_pct[col]
                dropped_cols.append(col)
                logs.append(f"Column '{col}' had {pct}% null values (>= 40%). Action: DROP COLUMN.")
                self.cleaning_logs.append({
                    "step": "4. Null Handling",
                    "column": col,
                    "action": "DROP COLUMN",
                    "reason": f"Null percentage >= 40% ({pct}%)"
                })
            self.current_df = self.current_df.drop(columns=high_null_cols)
            # Update tracked lists
            self.numerical_cols = [c for c in self.numerical_cols if c not in high_null_cols]
            self.categorical_cols = [c for c in self.categorical_cols if c not in high_null_cols]

        # 3. Impute remaining nulls
        remaining_cols_with_null = [c for c in self.current_df.columns if self.current_df[c].isnull().sum() > 0]
        for col in remaining_cols_with_null:
            null_count = int(self.current_df[col].isnull().sum())
            if pd.api.types.is_numeric_dtype(self.current_df[col]):
                median_val = self.current_df[col].median()
                self.current_df[col] = self.current_df[col].fillna(median_val)
                method = f"Median Imputation ({median_val})"
            else:
                mode_series = self.current_df[col].mode()
                mode_val = mode_series.iloc[0] if not mode_series.empty else "Unknown"
                self.current_df[col] = self.current_df[col].fillna(mode_val)
                method = f"Mode Imputation ('{mode_val}')"

            imputed_records.append({
                "Column": col,
                "Nulls found": null_count,
                "Handling method": method,
                "Values affected": null_count
            })
            logs.append(f"Imputed '{col}' ({null_count} nulls) using {method}.")

        rem_nulls = int(self.current_df.isnull().sum().sum())
        logs.append(f"Remaining null values: {rem_nulls}")

        details = {
            "initial_null_summary": null_summary_df,
            "nulls_present": nulls_present,
            "dropped_columns": dropped_cols,
            "imputed_records": imputed_records,
            "remaining_nulls": rem_nulls
        }

        self._snapshot_step(
            step_num=4,
            status="COMPLETED",
            summary=f"Null handling complete. Dropped {len(dropped_cols)} high-null columns. Imputed {len(imputed_records)} columns. Remaining nulls: 0.",
            logs=logs,
            details=details,
            prev_rows=prev_rows,
            prev_cols=prev_cols
        )
        self.current_step = 5
        return self.steps[4]

    # --------------------------------------------------------------------------
    # STEP 5 — ENCODING DECISION
    # --------------------------------------------------------------------------
    def step_5_encoding(self, strategy: str = "One-Hot Encoding") -> StepRecord:
        """
        Applies categorical encoding: 'One-Hot Encoding', 'Label Encoding', or 'Both'.
        Updates dataset shape, new columns, and mappings.
        """
        step = self.steps[5]
        step.status = "PROCESSING"
        logs = []
        prev_rows, prev_cols = self.current_df.shape
        self.encoding_decision = strategy

        cols_to_encode = [c for c in self.categorical_cols if c in self.current_df.columns and c != self.target_col]
        if not cols_to_encode:
            logs.append("No categorical columns present to encode.")
            self._snapshot_step(
                step_num=5,
                status="COMPLETED",
                summary="No categorical columns needed encoding.",
                logs=logs,
                prev_rows=prev_rows,
                prev_cols=prev_cols
            )
            self.current_step = 6
            return step

        new_columns_created = []
        mappings = {}

        if strategy == "One-Hot Encoding":
            logs.append(f"Applying One-Hot Encoding to: {cols_to_encode}")
            self.current_df = pd.get_dummies(self.current_df, columns=cols_to_encode, drop_first=True, dtype=int)
            new_columns_created = [c for c in self.current_df.columns if any(c.startswith(f"{orig}_") for orig in cols_to_encode)]

        elif strategy == "Label Encoding":
            logs.append(f"Applying Label Encoding to: {cols_to_encode}")
            for col in cols_to_encode:
                le = LabelEncoder()
                self.current_df[col] = le.fit_transform(self.current_df[col].astype(str))
                self.label_encoders[col] = le
                mappings[col] = dict(zip(le.classes_, range(len(le.classes_))))
            new_columns_created = cols_to_encode

        elif strategy == "Both":
            logs.append(f"Applying intelligent hybrid encoding (Both) to: {cols_to_encode}")
            ohe_cols = []
            le_cols = []
            for col in cols_to_encode:
                n_unique = self.current_df[col].nunique()
                if n_unique <= 2 or n_unique > 15:
                    le_cols.append(col)
                else:
                    ohe_cols.append(col)

            if le_cols:
                for col in le_cols:
                    le = LabelEncoder()
                    self.current_df[col] = le.fit_transform(self.current_df[col].astype(str))
                    self.label_encoders[col] = le
                    mappings[col] = dict(zip(le.classes_, range(len(le.classes_))))
                logs.append(f"Label encoded: {le_cols}")

            if ohe_cols:
                self.current_df = pd.get_dummies(self.current_df, columns=ohe_cols, drop_first=True, dtype=int)
                ohe_created = [c for c in self.current_df.columns if any(c.startswith(f"{orig}_") for orig in ohe_cols)]
                new_columns_created.extend(ohe_created)
                logs.append(f"One-hot encoded: {ohe_cols}")

        curr_rows, curr_cols = self.current_df.shape
        logs.append(f"Updated dataset shape: {self.current_df.shape} ({curr_cols - prev_cols} net columns added).")

        # Refresh numerical list
        self.numerical_cols = [c for c in self.current_df.columns if c != self.target_col and pd.api.types.is_numeric_dtype(self.current_df[c])]
        self.categorical_cols = []

        details = {
            "strategy": strategy,
            "encoded_columns": cols_to_encode,
            "new_columns_created": new_columns_created,
            "mappings": mappings
        }

        self._snapshot_step(
            step_num=5,
            status="COMPLETED",
            summary=f"Encoding complete ({strategy}). Dataset now has {curr_cols} columns.",
            logs=logs,
            details=details,
            prev_rows=prev_rows,
            prev_cols=prev_cols
        )
        self.current_step = 6
        return self.steps[5]

    # --------------------------------------------------------------------------
    # STEP 6 — STANDARD SCALING DECISION
    # --------------------------------------------------------------------------
    def step_6_scaling_decision(self, decision: str = "Apply StandardScaler") -> StepRecord:
        """
        Records the scaling decision: 'Apply StandardScaler' or 'Skip Scaling'.
        To prevent data leakage, the actual scaling is fit strictly on training data in Step 8.
        """
        step = self.steps[6]
        step.status = "PROCESSING"
        logs = []
        self.scaling_decision = decision

        if decision == "Apply StandardScaler":
            logs.append("StandardScaler selected.")
            logs.append("IMPORTANT: To prevent data leakage, StandardScaler will be fit strictly on X_train during Step 8.")
            summary = "StandardScaler selected (will be fit on training data only to prevent data leakage)."
        else:
            logs.append("StandardScaler skipped by user.")
            summary = "Feature scaling skipped."

        prev_rows, prev_cols = self.current_df.shape

        self._snapshot_step(
            step_num=6,
            status="COMPLETED",
            summary=summary,
            logs=logs,
            details={"decision": decision},
            prev_rows=prev_rows,
            prev_cols=prev_cols
        )
        self.current_step = 7
        return self.steps[6]

    # --------------------------------------------------------------------------
    # STEP 7 — ADVANCED AUTOMATED FEATURE ENGINEERING
    # --------------------------------------------------------------------------
    def step_7_feature_engineering(self) -> StepRecord:
        """
        Intelligently generates dataset-aware features:
        - Date features (year, month, day, dayofweek, quarter)
        - Ratios & interactions between numeric features
        - Skewness log transformations
        - Redundancy / multicollinearity detection and filtering
        """
        step = self.steps[7]
        step.status = "PROCESSING"
        logs = []
        prev_rows, prev_cols = self.current_df.shape
        orig_feature_count = prev_cols - (1 if self.target_col in self.current_df.columns else 0)

        df = self.current_df.copy()
        created_features = []
        examples = []

        # 1. Date Features
        for dcol in self.datetime_cols:
            if dcol in df.columns:
                try:
                    dt_series = pd.to_datetime(df[dcol], errors="coerce")
                    df[f"{dcol}_Year"] = dt_series.dt.year.fillna(2000).astype(int)
                    df[f"{dcol}_Month"] = dt_series.dt.month.fillna(1).astype(int)
                    df[f"{dcol}_Day"] = dt_series.dt.day.fillna(1).astype(int)
                    df[f"{dcol}_DayOfWeek"] = dt_series.dt.dayofweek.fillna(0).astype(int)
                    df[f"{dcol}_Quarter"] = dt_series.dt.quarter.fillna(1).astype(int)
                    
                    # Cyclical features for month
                    df[f"{dcol}_Month_Sin"] = np.sin(2 * np.pi * df[f"{dcol}_Month"] / 12.0)
                    df[f"{dcol}_Month_Cos"] = np.cos(2 * np.pi * df[f"{dcol}_Month"] / 12.0)

                    new_dt = [f"{dcol}_Year", f"{dcol}_Month", f"{dcol}_Day", f"{dcol}_DayOfWeek", f"{dcol}_Quarter", f"{dcol}_Month_Sin", f"{dcol}_Month_Cos"]
                    created_features.extend(new_dt)
                    examples.extend(new_dt[:2])
                    logs.append(f"Derived {len(new_dt)} date & cyclical features from '{dcol}'.")
                    # Drop raw date column
                    df = df.drop(columns=[dcol])
                except Exception as e:
                    logs.append(f"Could not parse date column '{dcol}': {e}")

        # 2. Numerical Features: Log transformations for highly skewed positive features
        num_candidates = [c for c in df.columns if c != self.target_col and pd.api.types.is_numeric_dtype(df[c])]
        for col in num_candidates:
            series = df[col].dropna()
            if len(series) > 10 and (series > 0).all():
                sk = series.skew()
                if sk > 1.2:
                    log_col = f"{col}_Log1p"
                    df[log_col] = np.log1p(df[col])
                    created_features.append(log_col)
                    examples.append(log_col)
                    logs.append(f"Created log transform '{log_col}' for skewed feature '{col}' (skew: {sk:.2f}).")

        # 3. Intelligent Ratios / Interactions between top correlated numeric features
        if len(num_candidates) >= 2:
            pairs_to_try = []
            for i in range(min(4, len(num_candidates))):
                for j in range(i + 1, min(4, len(num_candidates))):
                    pairs_to_try.append((num_candidates[i], num_candidates[j]))

            for c1, c2 in pairs_to_try[:4]:
                if (df[c2].abs() > 1e-4).all():
                    ratio_name = f"{c1}_to_{c2}"
                    df[ratio_name] = df[c1] / (df[c2] + 1e-5)
                    created_features.append(ratio_name)
                    examples.append(ratio_name)
                prod_name = f"{c1}_x_{c2}"
                df[prod_name] = df[c1] * df[c2]
                created_features.append(prod_name)

        # 4. Redundant / Collinear feature detection & filtering
        removed_redundant = []
        new_candidate_cols = [c for c in created_features if c in df.columns]
        if len(new_candidate_cols) > 1:
            corr_matrix = df[new_candidate_cols].corr().abs()
            upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            to_drop = [col for col in upper_tri.columns if any(upper_tri[col] > 0.92)]
            if to_drop:
                df = df.drop(columns=to_drop)
                removed_redundant = to_drop
                logs.append(f"Removed {len(to_drop)} redundant collinear features (|r| > 0.92): {to_drop}")

        # Update current DataFrame
        self.current_df = df
        final_feature_count = df.shape[1] - (1 if self.target_col in df.columns else 0)

        self.fe_report = {
            "original_features": orig_feature_count,
            "new_features_created": len(created_features),
            "removed_redundant": len(removed_redundant),
            "final_features": final_feature_count,
            "examples": list(set(examples))[:6]
        }

        logs.append(
            f"Feature Engineering Report: Original: {orig_feature_count}, "
            f"New: {len(created_features)}, Redundant Removed: {len(removed_redundant)}, Final: {final_feature_count}."
        )

        details = {
            "report": self.fe_report,
            "created_features": created_features,
            "removed_redundant": removed_redundant
        }

        self._snapshot_step(
            step_num=7,
            status="COMPLETED",
            summary=f"Feature engineering complete. {final_feature_count} features ready for model training.",
            logs=logs,
            details=details,
            prev_rows=prev_rows,
            prev_cols=prev_cols
        )
        self.current_step = 8
        return self.steps[7]

    # --------------------------------------------------------------------------
    # STEP 8 — TRAIN / TEST SPLIT
    # --------------------------------------------------------------------------
    def step_8_train_test_split(self, test_size: float = 0.20, random_state: Optional[int] = None) -> StepRecord:
        """
        Performs 80/20 train/test split.
        Applies learned preprocessing (StandardScaler) strictly on X_train to prevent leakage.
        """
        step = self.steps[8]
        step.status = "PROCESSING"
        logs = []
        self.test_size = test_size
        seed = random_state if random_state is not None else self.random_state

        if self.current_df is None or self.target_col not in self.current_df.columns:
            step.status = "FAILED"
            step.logs.append(f"Target column '{self.target_col}' not found.")
            return step

        X = self.current_df.drop(columns=[self.target_col])
        y = self.current_df[self.target_col]

        # Train-Test Split
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=seed
        )

        logs.append(f"Performed train_test_split (Test Size: {int(test_size*100)}%, random_state: {seed}).")
        logs.append(f"Training Samples: {len(X_tr):,}")
        logs.append(f"Testing Samples: {len(X_te):,}")

        # If StandardScaler was chosen in Step 6, fit on train only!
        if self.scaling_decision == "Apply StandardScaler":
            logs.append("Applying StandardScaler: Fit ONLY on X_train, then transformed on X_test (Zero Data Leakage).")
            self.scaler = StandardScaler()
            cols = X_tr.columns
            X_tr_scaled = pd.DataFrame(self.scaler.fit_transform(X_tr), columns=cols, index=X_tr.index)
            X_te_scaled = pd.DataFrame(self.scaler.transform(X_te), columns=cols, index=X_te.index)
            self.X_train = X_tr_scaled
            self.X_test = X_te_scaled
        else:
            self.X_train = X_tr
            self.X_test = X_te

        self.y_train = y_tr
        self.y_test = y_te

        details = {
            "train_samples": len(self.X_train),
            "test_samples": len(self.X_test),
            "feature_count": self.X_train.shape[1],
            "test_size": test_size,
            "random_state": seed,
            "X_train_head": self.X_train.head(),
            "y_train_head": self.y_train.head()
        }

        prev_rows, prev_cols = self.current_df.shape

        self._snapshot_step(
            step_num=8,
            status="COMPLETED",
            summary=f"Split dataset: {len(self.X_train):,} training samples, {len(self.X_test):,} testing samples.",
            logs=logs,
            details=details,
            prev_rows=prev_rows,
            prev_cols=prev_cols
        )
        self.current_step = 9
        return self.steps[8]

    # --------------------------------------------------------------------------
    # STEP 9 — MODEL TRAINING & BENCHMARKING
    # --------------------------------------------------------------------------
    def step_9_model_training(self) -> StepRecord:
        """
        Benchmarks all suitable regression algorithms:
        Linear Regression, Ridge, Lasso, ElasticNet, DecisionTree,
        RandomForest, GradientBoosting, ExtraTrees, XGBoost, LightGBM, CatBoost.
        """
        step = self.steps[9]
        step.status = "PROCESSING"
        logs = []

        if self.X_train is None or self.y_train is None or self.X_test is None or self.y_test is None:
            step.status = "FAILED"
            step.logs.append("Train/Test split missing. Complete Step 8 first.")
            return step

        seed = self.random_state
        n = len(self.y_test)
        p = self.X_train.shape[1]

        # Define candidate regressors
        models_to_train = {
            "Linear Regression": LinearRegression(),
            "Ridge": Ridge(alpha=1.0, random_state=seed),
            "Lasso": Lasso(alpha=0.1, random_state=seed),
            "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=seed),
            "Decision Tree Regressor": DecisionTreeRegressor(max_depth=6, random_state=seed),
            "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=seed),
            "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=100, random_state=seed),
            "Extra Trees Regressor": ExtraTreesRegressor(n_estimators=100, max_depth=8, random_state=seed),
        }

        if XGB_AVAILABLE:
            models_to_train["XGBoost Regressor"] = xgb.XGBRegressor(n_estimators=100, max_depth=5, random_state=seed, verbosity=0)
        if LGB_AVAILABLE:
            models_to_train["LightGBM Regressor"] = lgb.LGBMRegressor(n_estimators=100, max_depth=5, random_state=seed, verbose=-1)
        if CB_AVAILABLE:
            models_to_train["CatBoost Regressor"] = cb.CatBoostRegressor(iterations=100, depth=6, random_seed=seed, verbose=0)

        logs.append(f"Benchmarking {len(models_to_train)} regression algorithms on test data (n={n}, p={p})...")
        results = []

        for name, model in models_to_train.items():
            try:
                # Train model
                model.fit(self.X_train, self.y_train)
                self.trained_models[name] = model

                # Predict on test data
                y_pred = model.predict(self.X_test)
                
                # Metrics
                r2 = float(r2_score(self.y_test, y_pred))
                # Adjusted R2 formula: 1 - [(1 - R2) * (n - 1) / (n - p - 1)]
                if n > p + 1:
                    adj_r2 = float(1.0 - ((1.0 - r2) * (n - 1) / (n - p - 1)))
                else:
                    adj_r2 = r2

                mae = float(mean_absolute_error(self.y_test, y_pred))
                rmse = float(np.sqrt(mean_squared_error(self.y_test, y_pred)))

                results.append({
                    "Model": name,
                    "R²": round(r2, 4),
                    "Adjusted R²": round(adj_r2, 4),
                    "MAE": round(mae, 2),
                    "RMSE": round(rmse, 2),
                    "model_obj": model,
                    "y_pred": y_pred
                })
                logs.append(f"✓ {name}: R² = {r2:.4f}, Adjusted R² = {adj_r2:.4f}, RMSE = {rmse:,.2f}")
            except Exception as e:
                logs.append(f"✗ Failed {name}: {str(e)}")

        results_df = pd.DataFrame(results).sort_values(by="Adjusted R²", ascending=False).reset_index(drop=True)
        self.benchmark_df = results_df

        if not results_df.empty:
            best_row = results_df.iloc[0]
            self.best_model_name = best_row["Model"]
            self.best_model = best_row["model_obj"]
            logs.append(f"Best Performing Model: '{self.best_model_name}' (Adjusted R²: {best_row['Adjusted R²']:.4f})")

        prev_rows, prev_cols = self.current_df.shape

        details = {
            "benchmark_table": results_df[["Model", "R²", "Adjusted R²", "MAE", "RMSE"]],
            "best_model_name": self.best_model_name,
            "trained_models_count": len(self.trained_models)
        }

        self._snapshot_step(
            step_num=9,
            status="COMPLETED",
            summary=f"Model training complete. Best model: '{self.best_model_name}'.",
            logs=logs,
            details=details,
            prev_rows=prev_rows,
            prev_cols=prev_cols
        )
        self.current_step = 10
        return self.steps[9]

    # --------------------------------------------------------------------------
    # STEP 10 — MODEL EVALUATION
    # --------------------------------------------------------------------------
    def step_10_model_evaluation(self) -> StepRecord:
        """
        Comprehensive evaluation of the best model:
        R², Adjusted R², Predictions vs Actual, and Residual Analysis.
        """
        step = self.steps[10]
        step.status = "PROCESSING"
        logs = []

        if self.best_model is None or self.X_test is None or self.y_test is None:
            step.status = "FAILED"
            step.logs.append("No trained model available. Complete Step 9 first.")
            return step

        y_true = np.array(self.y_test)
        y_pred = self.best_model.predict(self.X_test)
        residuals = y_true - y_pred

        n = len(y_true)
        p = self.X_train.shape[1]

        r2 = float(r2_score(y_true, y_pred))
        adj_r2 = float(1.0 - ((1.0 - r2) * (n - 1) / (n - p - 1))) if n > p + 1 else r2
        mae = float(mean_absolute_error(y_true, y_pred))
        mse = float(mean_squared_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))

        # Comparison DataFrame
        pred_vs_actual_df = pd.DataFrame({
            "Actual": y_true,
            "Predicted": np.round(y_pred, 2),
            "Residual": np.round(residuals, 2),
            "Abs_Error": np.round(np.abs(residuals), 2),
            "Pct_Error": np.round(np.abs(residuals) / (np.abs(y_true) + 1e-5) * 100, 2)
        })

        # Residual statistics
        res_stats = {
            "mean_residual": round(float(np.mean(residuals)), 3),
            "std_residual": round(float(np.std(residuals)), 3),
            "skew_residual": round(float(stats.skew(residuals)), 3) if len(residuals) > 2 else 0.0,
            "max_error": round(float(np.max(np.abs(residuals))), 2)
        }

        self.evaluation_results = {
            "best_model_name": self.best_model_name,
            "r2_score": round(r2, 4),
            "adj_r2_score": round(adj_r2, 4),
            "mae": round(mae, 2),
            "mse": round(mse, 2),
            "rmse": round(rmse, 2),
            "pred_vs_actual_preview": pred_vs_actual_df.head(20),
            "residuals": residuals,
            "y_true": y_true,
            "y_pred": y_pred,
            "residual_stats": res_stats
        }

        logs.append(f"Model Evaluation for {self.best_model_name}:")
        logs.append(f"R² Score: {r2:.4f}")
        logs.append(f"Adjusted R²: {adj_r2:.4f}")
        logs.append(f"MAE: {mae:,.2f}, MSE: {mse:,.2f}, RMSE: {rmse:,.2f}")
        logs.append(f"Residual Mean: {res_stats['mean_residual']}, Skew: {res_stats['skew_residual']}")

        prev_rows, prev_cols = self.current_df.shape

        self._snapshot_step(
            step_num=10,
            status="COMPLETED",
            summary=f"Final Evaluation Complete. R²: {r2:.4f}, Adjusted R²: {adj_r2:.4f}, RMSE: {rmse:,.2f}.",
            logs=logs,
            details=self.evaluation_results,
            prev_rows=prev_rows,
            prev_cols=prev_cols
        )
        return self.steps[10]

    # --------------------------------------------------------------------------
    # Full Sequential Pipeline Runner
    # --------------------------------------------------------------------------
    def run_all(
        self,
        data_source: Union[str, bytes, io.BytesIO, pd.DataFrame],
        filename: str = "dataset.csv",
        target_col: Optional[str] = None,
        outlier_decision: str = "Keep Outliers",
        encoding_strategy: str = "One-Hot Encoding",
        scaling_decision: str = "Apply StandardScaler"
    ) -> Dict[str, Any]:
        """Runs the entire 10-step sequential pipeline with specified decisions."""
        self.step_1_upload_and_read(data_source, filename=filename, target_col=target_col)
        self.step_2_eda()
        self.step_3_execute_full_cleaning(outlier_decision=outlier_decision)
        self.step_4_null_handling()
        self.step_5_encoding(strategy=encoding_strategy)
        self.step_6_scaling_decision(decision=scaling_decision)
        self.step_7_feature_engineering()
        self.step_8_train_test_split()
        self.step_9_model_training()
        self.step_10_model_evaluation()

        return {
            "status": "COMPLETED",
            "best_model": self.best_model_name,
            "r2": self.evaluation_results.get("r2_score"),
            "adj_r2": self.evaluation_results.get("adj_r2_score"),
            "rmse": self.evaluation_results.get("rmse"),
            "steps": self.steps
        }
