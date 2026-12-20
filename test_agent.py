import os
import sys
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

from regression_agent import RegressionAgent, launch
from feature_engineering import AutoFeatureEngineer


def test_agent_9_steps_execution():
    print("=" * 60)
    print("🧪 1. Testing JupyterLab RegressionAgent Strict 9-Step Sequential Execution...")
    print("=" * 60)
    agent = RegressionAgent("sample_data.csv", auto_print_first=False)
    
    assert agent.df is not None, "DataFrame should be loaded"
    assert agent.target_col == "price", f"Expected target 'price', got {agent.target_col}"
    assert set(agent.cat_cols) == {'model', 'transmission', 'fuelType'}, f"Cat cols mismatch: {agent.cat_cols}"
    assert set(agent.num_cols) == {'year', 'mileage', 'tax', 'mpg', 'engineSize'}, f"Num cols mismatch: {agent.num_cols}"
    assert len(agent.steps) == 9, f"Expected exactly 9 sequential steps, got {len(agent.steps)}"
    print("✅ Auto-detection & 9 steps initialization passed!")

    # Execute all 9 cells sequentially in shared notebook namespace
    exec_namespace = {"agent": agent, "display": lambda x: None}
    for step in agent.steps:
        print(f"Compiling & Testing Step {step['step_num']}: {step['title']}...")
        code = step["code"]
        compile(code, f"<{step['id']}>", "exec")
        exec(code, exec_namespace)
        print(f"✅ Step {step['step_num']} executed successfully!")

    # Verify namespace variables created by the sequential steps
    assert "df_original" in exec_namespace, "df_original should be preserved"
    assert "df" in exec_namespace, "working df should exist"
    assert "X_train" in exec_namespace, "X_train missing"
    assert "X_test" in exec_namespace, "X_test missing"
    assert "y_train" in exec_namespace, "y_train missing"
    assert "y_test" in exec_namespace, "y_test missing"
    
    # HARD RESTRICTION VERIFICATION: LINEAR REGRESSION ONLY!
    assert "model" in exec_namespace, "model missing in namespace"
    assert isinstance(exec_namespace["model"], LinearRegression), "Model MUST be LinearRegression only!"
    
    # Evaluation metrics
    assert "r2" in exec_namespace, "r2 missing in namespace"
    assert "adjusted_r2" in exec_namespace, "adjusted_r2 missing in namespace"
    assert "prediction_df" in exec_namespace, "prediction_df missing in namespace"
    print(f"✅ Step 9 Linear Regression R2: {exec_namespace['r2']:.4f}, Adjusted R2: {exec_namespace['adjusted_r2']:.4f}")

    # Test scaling toggle with apply_scaling = False
    step7_code = agent.steps[6]["code"].replace("apply_scaling = True", "apply_scaling = False")
    exec_ns_unscaled = {"agent": agent, "display": lambda x: None, "df": exec_namespace["df"].copy(), "target_col": "price"}
    exec(step7_code, exec_ns_unscaled)
    assert exec_ns_unscaled["apply_scaling"] is False
    # Fit linear regression with unscaled data
    step8_code = agent.steps[7]["code"]
    exec(step8_code, exec_ns_unscaled)
    assert isinstance(exec_ns_unscaled["model"], LinearRegression)
    print("✅ apply_scaling = False toggle verified cleanly without scaling!")

    # Test agent.of() (Overfitting)
    of_code = agent.of()
    assert "OVERFITTING" in of_code
    of_res = agent.of(run=True)
    assert "ridge_model" in of_res and "lasso_model" in of_res
    print("✅ agent.of() passed!")

    # Test agent.uf() (Underfitting)
    uf_code = agent.uf()
    assert "UNDERFITTING" in uf_code
    uf_res = agent.uf(run=True)
    assert "poly_model" in uf_res
    print("✅ agent.uf() passed!")

    # Test agent.fe()
    fe_code = agent.fe()
    assert "AutoFeatureEngineer" in fe_code
    X_tr_fe, X_te_fe, afe_instance = agent.fe(run=True)
    assert X_tr_fe.shape[0] > 0 and X_te_fe.shape[0] > 0
    print("✅ agent.fe() passed!")


def test_notebook_file_generation():
    print("\n" + "=" * 60)
    print("🧪 2. Testing JupyterLab Notebook (.ipynb) Generation...")
    print("=" * 60)
    agent = RegressionAgent("sample_data.csv", auto_print_first=False)
    nb_path = "Linear_Regression_Agent.ipynb"
    agent.generate_notebook(nb_path)

    assert os.path.exists(nb_path), f"Notebook file {nb_path} was not created"
    import nbformat
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    assert len(nb.cells) >= 11  # Intro markdown + bootstrap cell + 9 step markdown/code pairs
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 9, f"Expected at least 9 code cells, found {len(code_cells)}"
    print(f"✅ Notebook verified with {len(nb.cells)} total cells and {len(code_cells)} code cells!")


def test_auto_feature_engineer_walmart():
    print("\n" + "=" * 60)
    print("🧪 3. Testing AutoFeatureEngineer on Walmart_Sales.csv (Dates & Cyclical)...")
    print("=" * 60)
    df = pd.read_csv("Walmart_Sales.csv")
    X = df.drop(columns=["Weekly_Sales"])
    y = df["Weekly_Sales"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    afe = AutoFeatureEngineer()
    X_train_fe = afe.fit_transform(X_train, y_train)
    X_test_fe = afe.transform(X_test)

    # Verifications
    assert "Date" in afe.datetime_cols_, "Date column should be detected as datetime"
    assert any("sin_month" in c for c in X_train_fe.columns), "Cyclical sin_month should be generated"
    assert any("cos_month" in c for c in X_train_fe.columns), "Cyclical cos_month should be generated"
    assert list(X_train_fe.columns) == list(X_test_fe.columns), "Train and Test columns must match exactly"
    assert not X_train_fe.isnull().any().any(), "Engineered train features must have zero null values"
    assert not X_test_fe.isnull().any().any(), "Engineered test features must have zero null values"

    # Train model
    model = LinearRegression().fit(X_train_fe, y_train)
    score = r2_score(y_test, model.predict(X_test_fe))
    print(f"✅ Walmart Test R2 with Linear Regression: {score * 100:.2f}%")
    print("✅ Walmart AutoFeatureEngineer passed!")


def test_sklearn_pipeline_compatibility():
    print("\n" + "=" * 60)
    print("🧪 4. Testing Scikit-Learn Pipeline Compatibility & Zero-Leakage...")
    print("=" * 60)
    df = pd.read_csv("sample_data.csv")
    X = df.drop(columns=["price"])
    y = df["price"]

    pipeline = Pipeline([
        ("auto_fe", AutoFeatureEngineer()),
        ("model", LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    assert not np.isnan(r2), "Pipeline prediction R2 should not be NaN"
    print(f"✅ Pipeline Fit & Predict successful! Test R2: {r2 * 100:.2f}%")
