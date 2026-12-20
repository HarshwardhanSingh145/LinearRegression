"""
JupyterLab Automated ML Agent — Linear Regression Only (Clean & Concise)
========================================================================
Step-by-step interactive notebook generator for JupyterLab.
Generates concise, cell-by-cell executable code without verbose bloat.
Hard restriction: ONLY Linear Regression is used.
"""

import os
import re
import warnings
from typing import Any, Dict, List, Optional
import pandas as pd
import numpy as np

try:
    from IPython import get_ipython
except ImportError:
    get_ipython = lambda: None


class RegressionAgent:
    """
    JupyterLab Automated Linear Regression Agent.
    Generates concise code cell-by-cell.
    """

    def __init__(
        self,
        default_csv: str = "Walmart_Sales.csv",
        auto_print_first: bool = True,
        granularity: str = "sections"
    ):
        self.csv_path = default_csv
        self.granularity = granularity
        self.df: Optional[pd.DataFrame] = None
        self.target_col: str = ""
        self.cat_cols: List[str] = []
        self.num_cols: List[str] = []
        self.date_cols: List[str] = []
        self.steps: List[Dict[str, Any]] = []
        self.current_step_idx: int = 0

        resolved = self._resolve_path(self.csv_path)
        if resolved:
            self.load_csv(resolved)
        else:
            self._setup_default_fallback()

        self.build_steps()

        if auto_print_first and len(self.steps) > 0:
            self.next()

    @staticmethod
    def _resolve_path(file_path: str) -> Optional[str]:
        if not file_path:
            return None
        clean = file_path.strip().strip("'\"")
        match = re.search(r'([a-zA-Z0-9_\-./ ]+\.(csv|xlsx|xls))', clean, re.IGNORECASE)
        candidate = match.group(1).strip() if match else clean

        candidates = [
            candidate,
            os.path.expanduser(candidate),
            os.path.join(os.getcwd(), os.path.basename(candidate)),
            os.path.join(os.path.expanduser("~"), "Downloads", os.path.basename(candidate)),
            os.path.join("/Users/admin/antigravity/LinearRegression", os.path.basename(candidate)),
        ]
        for p in candidates:
            if os.path.exists(p) and os.path.isfile(p):
                return os.path.abspath(p)
        return candidate if os.path.exists(candidate) else None

    def load_csv(self, file_path: str):
        resolved = self._resolve_path(file_path)
        if not resolved or not os.path.exists(resolved):
            raise FileNotFoundError(f"File not found: '{file_path}'")

        self.csv_path = resolved
        if resolved.lower().endswith((".xlsx", ".xls")):
            self.df = pd.read_excel(resolved)
        else:
            self.df = pd.read_csv(resolved)

        all_cols = list(self.df.columns)
        self.date_cols = [c for c in all_cols if any(t in c.lower() for t in ["date", "time"])]

        candidates = ["weekly_sales", "sales", "price", "charges", "target", "salary", "profit", "medv", "cost"]
        lower_cols = {c.lower(): c for c in all_cols}
        self.target_col = ""
        for cand in candidates:
            if cand in lower_cols:
                self.target_col = lower_cols[cand]
                break
        if not self.target_col:
            num_cands = [c for c in all_cols if pd.api.types.is_numeric_dtype(self.df[c])]
            self.target_col = num_cands[-1] if num_cands else all_cols[-1]

        features = [c for c in all_cols if c != self.target_col and c not in self.date_cols]
        self.cat_cols = [c for c in features if self.df[c].dtype == "object" or self.df[c].dtype.name == "category"]
        self.num_cols = [c for c in features if c not in self.cat_cols and pd.api.types.is_numeric_dtype(self.df[c])]

    def _setup_default_fallback(self):
        self.target_col = "Weekly_Sales"
        self.date_cols = ["Date"]
        self.num_cols = ["Store", "Holiday_Flag", "Temperature", "Fuel_Price", "CPI", "Unemployment"]
        self.cat_cols = []

    def build_steps(self):
        """Constructs concise, readable code for the pipeline cells."""
        csv_file = os.path.basename(self.csv_path) if os.path.exists(os.path.basename(self.csv_path)) else self.csv_path
        target = self.target_col
        cat_repr = repr(self.cat_cols)
        num_repr = repr(self.num_cols)

        # CELL 1 — DATA UPLOAD & READ
        code_1 = f'''# STEP 1 — DATA UPLOAD & READ
import pandas as pd
from IPython.display import display

file_path = "{csv_file}"
df = pd.read_excel(file_path) if file_path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(file_path)
df_original = df.copy()

target_col = "{target}"
numerical_cols = {num_repr}
categorical_cols = {cat_repr}

print(f"Dataset: {{df.shape[0]}} rows, {{df.shape[1]}} cols | Target: {{target_col}}")
display(df.head())

agent.next()
'''

        # CELL 2 — EDA
        code_2 = '''# STEP 2 — EDA
print("Shape:", df.shape)
print("\\n--- HEAD ---")
display(df.head())
print("\\n--- TAIL ---")
display(df.tail())
print("\\n--- INFO ---")
df.info()
print("\\n--- DESCRIBE ---")
display(df.describe())

print("\\n💡 NOTE: Aap chahein to abhi optional Data Visualisation step call kar sakte hain.")
display(df.head())

agent.next()
'''

        # CELL 3 — DATA CLEANING
        code_3 = '''# STEP 3 — DATA CLEANING
# 3.1 Duplicates
df = df.drop_duplicates().reset_index(drop=True)

# 3.2 Inconsistent Categories
for c in categorical_cols:
    if c in df.columns:
        df[c] = df[c].astype(str).str.strip().str.title()
        df[c] = df[c].replace({'M': 'Male', 'F': 'Female', 'Y': 'Yes', 'N': 'No'})

# 3.3 Outlier Handling (Choice: "Keep Outliers" | "Remove using IQR" | "Remove using Z-Score")
outlier_choice = "Keep Outliers"
if outlier_choice == "Remove using IQR":
    for c in numerical_cols:
        if c in df.columns:
            q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
            iqr = q3 - q1
            df = df[(df[c] >= q1 - 1.5 * iqr) & (df[c] <= q3 + 1.5 * iqr)].reset_index(drop=True)

# 3.4 Invalid Values (Domain bounds: age, weight, mileage >= 0)
for c in numerical_cols:
    if c in df.columns and any(t in c.lower() for t in ["age", "weight", "height", "mileage", "tax", "price"]):
        df = df[df[c] >= 0].reset_index(drop=True)

print("Cleaned Shape:", df.shape)
display(df.head())

agent.next()
'''

        # CELL 4 — NULL HANDLING
        code_4 = '''# STEP 4 — NULL VALUE HANDLING
display(df.isnull().sum())

# Drop columns with >= 40% nulls
high_null = df.columns[df.isnull().mean() >= 0.40].tolist()
if high_null:
    df = df.drop(columns=high_null)
    categorical_cols = [c for c in categorical_cols if c not in high_null]
    numerical_cols = [c for c in numerical_cols if c not in high_null]

# Impute: Numeric -> Median, Categorical -> Mode
for c in df.columns:
    if df[c].isnull().any():
        val = df[c].median() if pd.api.types.is_numeric_dtype(df[c]) else df[c].mode()[0]
        df[c] = df[c].fillna(val)

print("Remaining Nulls:", int(df.isnull().sum().sum()))
display(df.head())

agent.next()
'''

        # CELL 5 — ENCODING
        code_5 = '''# STEP 5 — ENCODING
encoding_method = "One-Hot Encoding"  # "One-Hot Encoding" | "Label Encoding" | "Both"
cols_to_enc = [c for c in categorical_cols if c in df.columns and c != target_col]

if cols_to_enc:
    if encoding_method == "One-Hot Encoding":
        df = pd.get_dummies(df, columns=cols_to_enc, drop_first=True, dtype=int)
    elif encoding_method == "Label Encoding":
        from sklearn.preprocessing import LabelEncoder
        for c in cols_to_enc:
            df[c] = LabelEncoder().fit_transform(df[c].astype(str))
    elif encoding_method == "Both":
        from sklearn.preprocessing import LabelEncoder
        ohe = [c for c in cols_to_enc if df[c].nunique() <= 10]
        lbl = [c for c in cols_to_enc if c not in ohe]
        for c in lbl:
            df[c] = LabelEncoder().fit_transform(df[c].astype(str))
        if ohe:
            df = pd.get_dummies(df, columns=ohe, drop_first=True, dtype=int)

print("Shape:", df.shape)
display(df.head())

agent.next()
'''

        # CELL 6 — AUTOMATED FEATURE ENGINEERING
        code_6 = '''# STEP 6 — AUTOMATED FEATURE ENGINEERING
orig_features = df.shape[1] - 1

# 1. Date Signals
for c in [col for col in df.columns if any(t in col.lower() for t in ["date", "time"]) and col != target_col]:
    dt = pd.to_datetime(df[c], errors="coerce")
    df[f"{c}_Year"] = dt.dt.year.fillna(2000).astype(int)
    df[f"{c}_Month"] = dt.dt.month.fillna(1).astype(int)
    df[f"{c}_Day"] = dt.dt.day.fillna(1).astype(int)
    df = df.drop(columns=[c])

# 2. Skewness Log & Interactions
nums = [c for c in df.columns if c != target_col and pd.api.types.is_numeric_dtype(df[c])]
for c in nums[:3]:
    if (df[c] > 0).all() and df[c].skew() > 1.2:
        df[f"{c}_Log1p"] = np.log1p(df[c])

if len(nums) >= 2:
    df[f"{nums[0]}_x_{nums[1]}"] = df[nums[0]] * df[nums[1]]

print(f"Features: {orig_features} -> {df.shape[1] - 1} (Shape: {df.shape})")
display(df.head())

agent.next()
'''

        # CELL 7 — TRAIN-TEST SPLIT
        code_7 = '''# STEP 7 — TRAIN-TEST SPLIT
from sklearn.model_selection import train_test_split

X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# ==========================================
# --- STANDARD SCALING (OPTIONAL) ---
# ==========================================
# Agar scaling nahi karni ho to True ko False kar dein:
apply_scaling = True

if apply_scaling:
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    cols = X_train.columns
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=cols, index=X_train.index)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=cols, index=X_test.index)
    print("✓ StandardScaler fit on X_train only (Zero Data Leakage).")
else:
    print("✓ Standard Scaling Skipped.")

print(f"Train: {len(X_train)} | Test: {len(X_test)} | Features: {X_train.shape[1]}")
display(X_train.head())
display(X_test.head())

agent.next()
'''

        # CELL 8 — LINEAR REGRESSION TRAINING
        code_8 = '''# STEP 8 — LINEAR REGRESSION TRAINING (LINEAR REGRESSION ONLY)
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"✓ Linear Regression Trained. Intercept: {model.intercept_:.2f}")

agent.next()
'''

        # CELL 9 — MODEL EVALUATION
        code_9 = '''# STEP 9 — MODEL EVALUATION
from sklearn.metrics import r2_score

r2 = r2_score(y_test, y_pred)
n, p = X_test.shape[0], X_test.shape[1]
adjusted_r2 = 1 - ((1 - r2) * (n - 1) / (n - p - 1)) if n > p + 1 else r2

print(f"Linear Regression Results -> R²: {r2:.4f} | Adjusted R²: {adjusted_r2:.4f}")

prediction_df = pd.DataFrame({"Actual": y_test, "Predicted": y_pred}).reset_index(drop=True)
display(prediction_df.head())
'''

        self.steps = [
            {"id": "step_1", "step_num": 1, "title": "Data Upload & Read", "code": code_1},
            {"id": "step_2", "step_num": 2, "title": "EDA", "code": code_2},
            {"id": "step_3", "step_num": 3, "title": "Data Cleaning", "code": code_3},
            {"id": "step_4", "step_num": 4, "title": "Null Handling", "code": code_4},
            {"id": "step_5", "step_num": 5, "title": "Encoding", "code": code_5},
            {"id": "step_6", "step_num": 6, "title": "Automated Feature Engineering", "code": code_6},
            {"id": "step_7", "step_num": 7, "title": "Train-Test Split", "code": code_7},
            {"id": "step_8", "step_num": 8, "title": "Linear Regression Training", "code": code_8},
            {"id": "step_9", "step_num": 9, "title": "Model Evaluation", "code": code_9},
        ]

    def next(self) -> Optional[str]:
        """Advances and injects code into the next Jupyter cell."""
        if self.current_step_idx >= len(self.steps):
            print("\n🎉 Pipeline Complete!")
            return None

        step = self.steps[self.current_step_idx]
        step_num = step["step_num"]
        title = step["title"]
        code = step["code"]

        self.current_step_idx += 1

        ip = get_ipython()
        if ip is not None:
            try:
                ip.set_next_input(code, replace=False)
            except Exception:
                pass

        if step_num > 1:
            print(f"✅ Step {step_num - 1} done -> ➡️ Next Cell: Step {step_num} ({title})\n")
        else:
            print(f"➡️ Cell 1: Step 1 ({title})\n")

        print(code)
        return code

    def step(self, step_number: int) -> Optional[str]:
        if 1 <= step_number <= len(self.steps):
            self.current_step_idx = step_number - 1
            return self.next()
        return None

    def __call__(self) -> Optional[str]:
        return self.next()

    def of(self, run: bool = False):
        code = "# OVERFITTING DIAGNOSIS\nfrom sklearn.linear_model import Ridge, Lasso\nridge = Ridge(alpha=1.0).fit(X_train, y_train)\nlasso = Lasso(alpha=0.1).fit(X_train, y_train)\n"
        if run and self.df is not None:
            from sklearn.linear_model import Ridge, Lasso
            from sklearn.model_selection import train_test_split
            X = self.df.drop(columns=[self.target_col], errors="ignore")
            X = pd.get_dummies(X, drop_first=True).select_dtypes(include=[np.number]).fillna(0)
            y = self.df[self.target_col]
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)
            return {"ridge_model": Ridge(alpha=1.0).fit(X_tr, y_tr), "lasso_model": Lasso(alpha=0.1).fit(X_tr, y_tr)}
        return code

    def uf(self, run: bool = False):
        code = "# UNDERFITTING DIAGNOSIS\nfrom sklearn.preprocessing import PolynomialFeatures\nfrom sklearn.pipeline import Pipeline\nfrom sklearn.linear_model import LinearRegression\npoly = Pipeline([('p', PolynomialFeatures(2)), ('lr', LinearRegression())]).fit(X_train, y_train)\n"
        if run and self.df is not None:
            from sklearn.preprocessing import PolynomialFeatures
            from sklearn.pipeline import Pipeline
            from sklearn.linear_model import LinearRegression
            from sklearn.model_selection import train_test_split
            X = self.df.drop(columns=[self.target_col], errors="ignore")
            X = pd.get_dummies(X, drop_first=True).select_dtypes(include=[np.number]).fillna(0)
            y = self.df[self.target_col]
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)
            return {"poly_model": Pipeline([('p', PolynomialFeatures(2)), ('lr', LinearRegression())]).fit(X_tr, y_tr)}
        return code

    def fe(self, run: bool = False):
        code = "# AutoFeatureEngineer Pipeline\nfrom feature_engineering import AutoFeatureEngineer\nafe = AutoFeatureEngineer()\nX_tr_fe = afe.fit_transform(X_train, y_train)\nX_te_fe = afe.transform(X_test)\n"
        if run and self.df is not None:
            from feature_engineering import AutoFeatureEngineer
            from sklearn.model_selection import train_test_split
            X = self.df.drop(columns=[self.target_col], errors="ignore")
            y = self.df[self.target_col]
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)
            afe = AutoFeatureEngineer()
            return afe.fit_transform(X_tr, y_tr), afe.transform(X_te), afe
        return code

    def feature_engineering(self, run: bool = False):
        return self.fe(run=run)

    def generate_notebook(self, output_path: str = "Linear_Regression_Agent.ipynb"):
        """Generates concise .ipynb notebook with sequential cells."""
        import nbformat as nbf
        nb = nbf.v4.new_notebook()

        nb.cells.append(nbf.v4.new_markdown_cell(
            "# 🤖 JupyterLab Linear Regression Agent\n\n"
            "Strict sequential pipeline. **Linear Regression Only**."
        ))

        bootstrap_code = f"from regression_agent import launch\nagent = launch('{os.path.basename(self.csv_path)}')"
        nb.cells.append(nbf.v4.new_code_cell(bootstrap_code))

        for step in self.steps:
            nb.cells.append(nbf.v4.new_markdown_cell(f"### Step {step['step_num']}: {step['title']}"))
            nb.cells.append(nbf.v4.new_code_cell(step["code"]))

        with open(output_path, "w", encoding="utf-8") as f:
            nbf.write(nb, f)

        return output_path


def launch(default_csv: str = "Walmart_Sales.csv", granularity: str = "sections") -> RegressionAgent:
    return RegressionAgent(default_csv, auto_print_first=True, granularity=granularity)
