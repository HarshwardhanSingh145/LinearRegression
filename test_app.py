"""
Interactive Streamlit App Automated Test
=========================================
Simulates user interaction through all 10 sequential pipeline steps using AppTest.
"""

import pytest
from streamlit.testing.v1 import AppTest


def test_streamlit_app_full_workflow():
    at = AppTest.from_file("app.py", default_timeout=30.0)
    at.run()
    
    # 1. Click Quick Load 'Car Data'
    car_btn = [b for b in at.button if "Car Data" in b.label][0]
    car_btn.click().run(timeout=30.0)
    assert at.session_state["pipeline"].steps[1].status == "COMPLETED"
    assert at.session_state["pipeline"].current_df.shape[0] == 20

    # 2. Click Run EDA
    eda_btn = [b for b in at.button if "Run Automated EDA" in b.label][0]
    eda_btn.click().run(timeout=30.0)
    assert at.session_state["pipeline"].steps[2].status == "COMPLETED"

    # 3. Click Continue to Data Cleaning
    cont_btn = [b for b in at.button if "Continue to Data Cleaning" in b.label][0]
    cont_btn.click().run(timeout=30.0)
    assert at.session_state["pipeline"].current_step >= 3

    # 4. Outlier decision: Keep Outliers
    keep_btn = [b for b in at.button if "Keep Outliers" in b.label][0]
    keep_btn.click().run(timeout=30.0)
    assert at.session_state["pipeline"].steps[3].status == "COMPLETED"

    # 5. Null Value Handling
    null_btn = [b for b in at.button if "Null Value Handling" in b.label][0]
    null_btn.click().run(timeout=30.0)
    assert at.session_state["pipeline"].steps[4].status == "COMPLETED"

    # 6. Apply Encoding
    enc_btn = [b for b in at.button if "Apply One-Hot Encoding" in b.label][0]
    enc_btn.click().run(timeout=30.0)
    assert at.session_state["pipeline"].steps[5].status == "COMPLETED"

    # 7. Apply StandardScaler
    scale_btn = [b for b in at.button if "Apply StandardScaler" in b.label][0]
    scale_btn.click().run(timeout=30.0)
    assert at.session_state["pipeline"].steps[6].status == "COMPLETED"

    # 8. Feature Engineering
    fe_btn = [b for b in at.button if "Feature Engineering" in b.label][0]
    fe_btn.click().run(timeout=30.0)
    assert at.session_state["pipeline"].steps[7].status == "COMPLETED"

    # 9. Train-Test Split
    split_btn = [b for b in at.button if "Perform Train-Test Split" in b.label][0]
    split_btn.click().run(timeout=30.0)
    assert at.session_state["pipeline"].steps[8].status == "COMPLETED"

    # 10. Train & Benchmark Models
    train_btn = [b for b in at.button if "Train & Benchmark Models" in b.label][0]
    train_btn.click().run(timeout=60.0)
    assert at.session_state["pipeline"].steps[9].status == "COMPLETED"
    assert at.session_state["pipeline"].best_model_name is not None

    # 11. Final Evaluation
    eval_btn = [b for b in at.button if "Evaluate Champion Model" in b.label][0]
    eval_btn.click().run(timeout=30.0)
    assert at.session_state["pipeline"].steps[10].status == "COMPLETED"
    assert at.session_state["pipeline"].evaluation_results["r2_score"] is not None

    # Verify Global Rule: df_head preview is present for all completed steps
    for step_num in range(1, 11):
        step_rec = at.session_state["pipeline"].steps[step_num]
        assert step_rec.status == "COMPLETED"
        assert step_rec.df_head is not None
