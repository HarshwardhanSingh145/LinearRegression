"""
Unit Tests for Automated Machine Learning Pipeline Engine
==========================================================
Verifies all 10 sequential steps, user decision options, and edge cases.
"""

import os
import pytest
import numpy as np
import pandas as pd

from ml_pipeline import AutomatedMLPipeline


def test_step_1_upload_and_read():
    pipeline = AutomatedMLPipeline()
    step1 = pipeline.step_1_upload_and_read("sample_data.csv", filename="sample_data.csv")
    
    assert step1.status == "COMPLETED"
    assert step1.rows == 20
    assert step1.columns == 9
    assert pipeline.target_col == "price"
    assert "transmission" in pipeline.categorical_cols
    assert "year" in pipeline.numerical_cols
    assert step1.df_head is not None
    assert len(step1.df_head) <= 5
    assert pipeline.raw_df is not None
    assert pipeline.raw_df.shape == (20, 9)


def test_step_2_eda():
    pipeline = AutomatedMLPipeline()
    pipeline.step_1_upload_and_read("sample_data.csv", filename="sample_data.csv")
    step2 = pipeline.step_2_eda()

    assert step2.status == "COMPLETED"
    assert "head" in step2.details
    assert "tail" in step2.details
    assert "describe_numerical" in step2.details
    assert "Aap chahein to abhi apne data ko aur deeply visualise kar sakte hain" in step2.details["note"]
    assert step2.df_head is not None


def test_step_3_duplicates_and_inconsistent():
    dirty_data = pd.DataFrame({
        "gender": ["Male", "male", "MALE", "M", "m", "Female", "female", "Female", "Female", "Female", "Female"],
        "age": [25, 30, 28, 45, 29, 32, 28, 40, 35, 33, 33],
        "income": [50000, 52000, 48000, 1500000, 51000, 53000, 49000, 55000, 54000, 50000, 50000],  # 1500000 is outlier
        "target": [100, 110, 95, 200, 105, 115, 102, 120, 112, 108, 108]
    })

    pipeline = AutomatedMLPipeline()
    pipeline.step_1_upload_and_read(dirty_data, filename="dirty_test.csv", target_col="target")

    # 3.1 Duplicates
    dup_res = pipeline.step_3_1_duplicate_check()
    assert dup_res["duplicates"] == 1
    assert len(pipeline.current_df) == 10

    # 3.2 Inconsistent categoricals
    cat_fixes = pipeline.step_3_2_inconsistent_categoricals()
    assert len(cat_fixes) > 0
    unique_genders = pipeline.current_df["gender"].unique()
    assert "Male" in unique_genders
    assert "M" not in unique_genders
    assert "male" not in unique_genders

    # 3.3 Outliers
    outliers = pipeline.step_3_3_detect_outliers()
    assert "income" in outliers
    assert outliers["income"]["iqr"]["count"] >= 1
    outlier_res = pipeline.step_3_3_apply_outlier_decision("Remove using IQR")
    assert outlier_res["removed_rows"] >= 1


def test_step_3_4_invalid_entry_detection():
    # Synthetic dataset with logically impossible values:
    # negative weight, negative age, impossible BMI
    invalid_data = pd.DataFrame({
        "age": [25, 30, -5, 45, 29],         # -5 is invalid age
        "weight": [70.0, 65.0, 80.0, -33.0, 75.0], # -33 is invalid weight
        "bmi": [22.0, 24.0, 244.0, 26.0, 25.0],    # 244 is impossible BMI
        "target": [10, 20, 30, 40, 50]
    })

    pipeline = AutomatedMLPipeline()
    pipeline.step_1_upload_and_read(invalid_data, filename="invalid_test.csv", target_col="target")
    invalid_records = pipeline.step_3_4_invalid_entry_detection(auto_clean=True)

    assert len(invalid_records) >= 3
    # Check all invalid records were dropped
    assert (pipeline.current_df["age"] >= 0).all()
    assert (pipeline.current_df["weight"] > 0).all()
    assert (pipeline.current_df["bmi"] <= 150).all()


def test_step_4_null_handling():
    null_data = pd.DataFrame({
        "A": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "Cabin": [np.nan, "C1", np.nan, np.nan, "C2", np.nan, np.nan, "C3", np.nan, np.nan], # 70% null -> DROP
        "Age": [20, 25, np.nan, 35, 40, 45, 50, 55, 60, 65], # 10% null -> Median
        "City": ["NY", "LA", "NY", np.nan, "LA", "NY", "SF", "LA", "NY", "SF"], # 10% null -> Mode ('NY')
        "target": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    })

    pipeline = AutomatedMLPipeline()
    pipeline.step_1_upload_and_read(null_data, filename="null_test.csv", target_col="target")
    step4 = pipeline.step_4_null_handling()

    assert step4.status == "COMPLETED"
    assert "Cabin" not in pipeline.current_df.columns
    assert pipeline.current_df["Age"].isnull().sum() == 0
    assert pipeline.current_df["City"].isnull().sum() == 0
    assert step4.details["remaining_nulls"] == 0
    assert step4.df_head is not None


def test_step_5_encodings():
    for strategy in ["One-Hot Encoding", "Label Encoding", "Both"]:
        pipeline = AutomatedMLPipeline()
        pipeline.step_1_upload_and_read("sample_data.csv", filename="sample_data.csv")
        pipeline.step_4_null_handling()
        step5 = pipeline.step_5_encoding(strategy=strategy)

        assert step5.status == "COMPLETED"
        assert pipeline.current_df.shape[0] == 20
        for col in pipeline.current_df.columns:
            assert pd.api.types.is_numeric_dtype(pipeline.current_df[col])


def test_step_6_to_10_end_to_end_sample_data():
    pipeline = AutomatedMLPipeline()
    pipeline.step_1_upload_and_read("sample_data.csv", filename="sample_data.csv", target_col="price")
    pipeline.step_2_eda()
    pipeline.step_3_execute_full_cleaning(outlier_decision="Keep Outliers")
    pipeline.step_4_null_handling()
    pipeline.step_5_encoding(strategy="One-Hot Encoding")
    pipeline.step_6_scaling_decision(decision="Apply StandardScaler")
    pipeline.step_7_feature_engineering()
    pipeline.step_8_train_test_split(test_size=0.20, random_state=42)
    pipeline.step_9_model_training()
    pipeline.step_10_model_evaluation()

    assert pipeline.steps[8].status == "COMPLETED"
    assert pipeline.steps[9].status == "COMPLETED"
    assert pipeline.steps[10].status == "COMPLETED"
    assert pipeline.benchmark_df is not None
    assert len(pipeline.benchmark_df) >= 8
    assert "Linear Regression" in pipeline.benchmark_df["Model"].values
    assert pipeline.best_model_name is not None
    assert pipeline.evaluation_results["r2_score"] is not None
    assert pipeline.evaluation_results["adj_r2_score"] is not None

    # Verify Global Rule: df_head is recorded for EVERY completed step!
    for step_num in range(1, 11):
        step_rec = pipeline.steps[step_num]
        assert step_rec.status == "COMPLETED", f"Step {step_num} is not COMPLETED"
        assert step_rec.df_head is not None, f"Step {step_num} missing df_head"
        assert step_rec.rows > 0, f"Step {step_num} missing rows count"
        assert step_rec.columns > 0, f"Step {step_num} missing columns count"


def test_end_to_end_walmart_sales():
    pipeline = AutomatedMLPipeline()
    res = pipeline.run_all(
        data_source="Walmart_Sales.csv",
        filename="Walmart_Sales.csv",
        target_col="Weekly_Sales",
        outlier_decision="Keep Outliers",
        encoding_strategy="One-Hot Encoding",
        scaling_decision="Apply StandardScaler"
    )

    assert res["status"] == "COMPLETED"
    assert res["best_model"] is not None
    assert pipeline.steps[7].details["report"]["final_features"] > 0
    assert len(pipeline.X_train) + len(pipeline.X_test) == 6435
    assert pipeline.evaluation_results["r2_score"] > 0.80
