"""
Automated Machine Learning AI Agent — Interactive Web Application
=================================================================
A sequential, step-by-step ML pipeline dashboard with decision checkpoints,
audit logs, visualizations, and global DataFrame tracking after every step.
"""

import io
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from ml_pipeline import AutomatedMLPipeline, StepRecord

# -----------------------------------------------------------------------------
# Streamlit Page Config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Automated ML AI Agent Pipeline",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Custom Styling (Dark/Light Modern Glassmorphic Design)
# -----------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        padding: 24px;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
        margin-bottom: 24px;
    }
    
    .main-title {
        color: #f8fafc;
        font-size: 26px;
        font-weight: 700;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    
    .main-subtitle {
        color: #94a3b8;
        font-size: 14px;
        margin-top: 6px;
        margin-bottom: 0;
    }
    
    .step-card {
        background: #1e293b;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.06);
        margin-bottom: 20px;
    }
    
    .step-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .badge-completed {
        background: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.3);
    }
    
    .badge-processing {
        background: rgba(234, 179, 8, 0.15);
        color: #facc15;
        border: 1px solid rgba(234, 179, 8, 0.3);
    }
    
    .badge-waiting {
        background: rgba(249, 115, 22, 0.15);
        color: #fb923c;
        border: 1px solid rgba(249, 115, 22, 0.3);
    }
    
    .badge-upcoming {
        background: rgba(148, 163, 184, 0.1);
        color: #94a3b8;
        border: 1px solid rgba(148, 163, 184, 0.2);
    }
    
    .preview-box {
        background: #0f172a;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 16px;
        margin-top: 16px;
    }
    
    .preview-header {
        font-size: 14px;
        font-weight: 600;
        color: #38bdf8;
        margin-bottom: 8px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    
    .metric-pill {
        display: inline-block;
        background: #334155;
        color: #f1f5f9;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 12px;
        font-family: 'JetBrains Mono', monospace;
        margin-right: 6px;
    }
    
    .hindi-note {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.8) 0%, rgba(15, 23, 42, 0.9) 100%);
        border-left: 4px solid #f59e0b;
        border-radius: 0 8px 8px 0;
        padding: 14px 18px;
        margin: 14px 0;
        color: #fef3c7;
        font-size: 14px;
        line-height: 1.6;
    }
    
    .cleaning-tag {
        background: rgba(239, 68, 68, 0.12);
        color: #f87171;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 11px;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Initialize Session State
# -----------------------------------------------------------------------------
if "pipeline" not in st.session_state:
    st.session_state.pipeline = AutomatedMLPipeline(random_state=42)
if "show_viz_step2" not in st.session_state:
    st.session_state.show_viz_step2 = False
if "outlier_method_choice" not in st.session_state:
    st.session_state.outlier_method_choice = "Keep Outliers"
if "encoding_choice" not in st.session_state:
    st.session_state.encoding_choice = "One-Hot Encoding"
if "scaling_choice" not in st.session_state:
    st.session_state.scaling_choice = "Apply StandardScaler"
if "dataset_loaded" not in st.session_state:
    st.session_state.dataset_loaded = False


pipeline: AutomatedMLPipeline = st.session_state.pipeline


# -----------------------------------------------------------------------------
# Header Component
# -----------------------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <div class="main-title">
        <span>🤖</span> Automated Machine Learning AI Agent Pipeline
    </div>
    <p class="main-subtitle">
        Strict 10-Step Sequential Pipeline &bull; Interactive Decision Checkpoints &bull; Zero Data Leakage &bull; Multi-Model Regression Leaderboard
    </p>
</div>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Sidebar: Pipeline Progress & Quick Datasets
# -----------------------------------------------------------------------------
with st.sidebar:
    st.subheader("📋 Pipeline Navigator")
    
    step_titles = [
        "1. Data Upload & Read",
        "2. EDA & Visualisation",
        "3. Data Cleaning",
        "4. Null Value Handling",
        "5. Categorical Encoding",
        "6. Standard Scaling",
        "7. Feature Engineering",
        "8. Train / Test Split",
        "9. Model Training",
        "10. Model Evaluation"
    ]
    
    for i, title in enumerate(step_titles, 1):
        step_rec = pipeline.steps[i]
        status = step_rec.status
        if status == "COMPLETED":
            badge = "🟢 Completed"
        elif status == "PROCESSING":
            badge = "🟡 Processing"
        elif status == "WAITING_FOR_USER":
            badge = "🟠 Waiting"
        else:
            badge = "⚪ Up Next"
        
        # Highlight current step
        is_active = (pipeline.current_step == i)
        prefix = "👉 " if is_active else ""
        st.caption(f"{prefix}**{title}** — {badge}")

    st.markdown("---")
    st.subheader("⚡ Quick Load Benchmark Datasets")
    
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🚗 Car Data", use_container_width=True, help="Load sample_data.csv (Used cars)"):
            pipeline = AutomatedMLPipeline(random_state=42)
            st.session_state.pipeline = pipeline
            pipeline.step_1_upload_and_read("sample_data.csv", filename="sample_data.csv", target_col="price")
            st.session_state.dataset_loaded = True
            st.rerun()
            
    with col_b:
        if st.button("🛒 Walmart", use_container_width=True, help="Load Walmart_Sales.csv (Weekly Sales)"):
            pipeline = AutomatedMLPipeline(random_state=42)
            st.session_state.pipeline = pipeline
            pipeline.step_1_upload_and_read("Walmart_Sales.csv", filename="Walmart_Sales.csv", target_col="Weekly_Sales")
            st.session_state.dataset_loaded = True
            st.rerun()

    if st.button("🔄 Reset Entire Pipeline", use_container_width=True):
        st.session_state.pipeline = AutomatedMLPipeline(random_state=42)
        st.session_state.dataset_loaded = False
        st.session_state.show_viz_step2 = False
        st.rerun()


# -----------------------------------------------------------------------------
# Global DataFrame Preview Component (Mandatory After Every Step)
# -----------------------------------------------------------------------------
def render_step_df_preview(step_num: int):
    step_rec = pipeline.steps[step_num]
    if step_rec.status != "COMPLETED" or step_rec.df_head is None:
        return

    st.markdown(f"""
    <div class="preview-box">
        <div class="preview-header">
            <span>📊 Step {step_num} Complete: Current DataFrame Preview (<code>df.head()</code>)</span>
            <div>
                <span class="metric-pill">Rows: {step_rec.rows:,}</span>
                <span class="metric-pill">Columns: {step_rec.columns}</span>
                {f'<span class="metric-pill" style="color: #4ade80;">+ {step_rec.cols_added} Cols</span>' if step_rec.cols_added > 0 else ''}
                {f'<span class="metric-pill" style="color: #f87171;">- {step_rec.cols_removed} Cols</span>' if step_rec.cols_removed > 0 else ''}
                {f'<span class="metric-pill" style="color: #f87171;">- {step_rec.rows_removed:,} Rows</span>' if step_rec.rows_removed > 0 else ''}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.dataframe(step_rec.df_head, use_container_width=True)


step1 = pipeline.steps[1]
step2 = pipeline.steps[2]
step3 = pipeline.steps[3]
step4 = pipeline.steps[4]
step5 = pipeline.steps[5]
step6 = pipeline.steps[6]
step7 = pipeline.steps[7]
step8 = pipeline.steps[8]
step9 = pipeline.steps[9]
step10 = pipeline.steps[10]

# =============================================================================
# STEP 1 — DATA UPLOAD & DATA READING
# =============================================================================
with st.container():
    status_class = "badge-completed" if step1.status == "COMPLETED" else "badge-waiting"
    
    st.markdown(f"""
    ### 📂 STEP 1 — DATA UPLOAD & DATA READING
    <span class="step-badge {status_class}">Status: {step1.status}</span>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload a dataset file (Supported formats: CSV, Excel .xlsx, .xls)",
        type=["csv", "xlsx", "xls"],
        key="file_uploader_step1"
    )

    if uploaded_file is not None and not st.session_state.dataset_loaded:
        pipeline = AutomatedMLPipeline(random_state=42)
        st.session_state.pipeline = pipeline
        bytes_data = uploaded_file.read()
        pipeline.step_1_upload_and_read(io.BytesIO(bytes_data), filename=uploaded_file.name)
        st.session_state.dataset_loaded = True
        st.rerun()

    if step1.status == "COMPLETED" and pipeline.current_df is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Dataset Name", pipeline.dataset_name)
        c2.metric("Total Rows", f"{step1.rows:,}")
        c3.metric("Total Columns", f"{step1.columns}")
        c4.metric("Target Feature", str(pipeline.target_col))

        # Target Column selector if user wants to change target
        all_cols = list(pipeline.current_df.columns)
        default_idx = all_cols.index(pipeline.target_col) if pipeline.target_col in all_cols else 0
        selected_target = st.selectbox(
            "🎯 Select or Confirm Target Column for Regression:",
            options=all_cols,
            index=default_idx,
            key="target_col_selector"
        )
        if selected_target != pipeline.target_col:
            pipeline.target_col = selected_target
            pipeline._detect_columns(selected_target)
            st.rerun()

        col_num, col_cat = st.columns(2)
        with col_num:
            st.write(f"**Numerical Columns ({len(pipeline.numerical_cols)}):**")
            st.write(", ".join([f"`{c}`" for c in pipeline.numerical_cols]) or "None")
        with col_cat:
            st.write(f"**Categorical Columns ({len(pipeline.categorical_cols)}):**")
            st.write(", ".join([f"`{c}`" for c in pipeline.categorical_cols]) or "None")

        render_step_df_preview(1)


# =============================================================================
# STEP 2 — EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
if step1.status == "COMPLETED":
    st.markdown("---")
    step2 = pipeline.steps[2]
    status_class = "badge-completed" if step2.status == "COMPLETED" else "badge-waiting"
    
    st.markdown(f"""
    ### 🔍 STEP 2 — EXPLORATORY DATA ANALYSIS (EDA)
    <span class="step-badge {status_class}">Status: {step2.status}</span>
    """, unsafe_allow_html=True)

    if step2.status == "NOT_STARTED":
        if st.button("🚀 Run Automated EDA (head, tail, shape, info, describe)", key="btn_run_eda"):
            pipeline.step_2_eda()
            st.rerun()

    if step2.status == "COMPLETED":
        tab1, tab2, tab3, tab4 = st.tabs(["Head & Tail", "Dataset Info & Shape", "Describe Statistics", "Categorical Distributions"])
        
        with tab1:
            st.write("**`df.head()`**")
            st.dataframe(step2.details["head"], use_container_width=True)
            st.write("**`df.tail()`**")
            st.dataframe(step2.details["tail"], use_container_width=True)
            
        with tab2:
            st.write(f"**Dataset Shape:** `{step2.details['shape'][0]:,} rows, {step2.details['shape'][1]} columns`")
            st.write("**`df.info()` output:**")
            st.code(step2.details["info_text"], language="text")

        with tab3:
            st.write("**`df.describe()` (Numerical):**")
            if not step2.details["describe_numerical"].empty:
                st.dataframe(step2.details["describe_numerical"], use_container_width=True)
            else:
                st.info("No numerical columns present.")

            if step2.details["describe_categorical"] is not None:
                st.write("**`df.describe()` (Categorical):**")
                st.dataframe(step2.details["describe_categorical"], use_container_width=True)

        with tab4:
            st.write("**Categorical Value Frequencies:**")
            if step2.details["cat_summaries"]:
                for col_name, val_dict in step2.details["cat_summaries"].items():
                    st.write(f"**Column: `{col_name}`**")
                    st.bar_chart(pd.Series(val_dict))
            else:
                st.info("No categorical columns found.")

        # Mandatory Hindi EDA Note
        st.markdown(f"""
        <div class="hindi-note">
            {step2.details["note"]}
        </div>
        """, unsafe_allow_html=True)

        # Decision buttons: Continue or Open Visualisation
        btn_col1, btn_col2 = st.columns([1, 1])
        with btn_col1:
            if st.button("📊 Open Data Visualisation / Advanced EDA", key="btn_open_viz"):
                st.session_state.show_viz_step2 = True
                st.rerun()
        with btn_col2:
            if st.button("➡️ Continue to Data Cleaning", key="btn_cont_step3", type="primary"):
                st.session_state.show_viz_step2 = False
                pipeline.current_step = 3
                st.rerun()

        # Render optional Visualisations if requested
        if st.session_state.show_viz_step2:
            st.markdown("#### 📈 Advanced Data Visualisation Dashboard")
            df = pipeline.current_df
            num_cols = [c for c in pipeline.numerical_cols if c in df.columns]

            if len(num_cols) >= 2:
                vcol1, vcol2 = st.columns(2)
                with vcol1:
                    st.write("**Correlation Matrix Heatmap**")
                    fig, ax = plt.subplots(figsize=(6, 4))
                    corr = df[num_cols].corr()
                    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, ax=ax, square=True)
                    st.pyplot(fig)
                    plt.close(fig)

                with vcol2:
                    st.write(f"**Distribution of Target: `{pipeline.target_col}`**")
                    fig, ax = plt.subplots(figsize=(6, 4))
                    if pipeline.target_col in df.columns and pd.api.types.is_numeric_dtype(df[pipeline.target_col]):
                        sns.histplot(df[pipeline.target_col], kde=True, ax=ax, color="#38bdf8")
                    st.pyplot(fig)
                    plt.close(fig)

            if st.button("✅ Done Visualising (Return to Pipeline)", key="btn_close_viz"):
                st.session_state.show_viz_step2 = False
                pipeline.current_step = 3
                st.rerun()

        render_step_df_preview(2)


# =============================================================================
# STEP 3 — DATA CLEANING (3.1 -> 3.2 -> 3.3 -> 3.4)
# =============================================================================
if step2.status == "COMPLETED" and pipeline.current_step >= 3:
    st.markdown("---")
    step3 = pipeline.steps[3]
    status_class = "badge-completed" if step3.status == "COMPLETED" else "badge-waiting"

    st.markdown(f"""
    ### 🧹 STEP 3 — DATA CLEANING
    <span class="step-badge {status_class}">Status: {step3.status}</span>
    """, unsafe_allow_html=True)

    # 3.1 & 3.2 Preview checks before user decision on Outliers (3.3)
    if step3.status == "NOT_STARTED":
        st.write("**Executing Preliminary Cleaning Checks (Duplicates & Inconsistent Categories)...**")
        dup_count = int(pipeline.current_df.duplicated().sum())
        total_r = len(pipeline.current_df)
        dup_pct = (dup_count / total_r * 100) if total_r > 0 else 0.0

        st.info(f"**3.1 Duplicate Rows Detected:** `{dup_count}` ({dup_pct:.2f}% of dataset). Will be dropped automatically.")

        # 3.2 Inconsistent preview
        st.write("**3.2 Inconsistent Categorical Value Check:**")
        inconsistent_found = False
        for col in pipeline.categorical_cols:
            vals = pipeline.current_df[col].dropna().astype(str).unique()
            # Look for case variations
            lower_map = {}
            for v in vals:
                k = v.strip().lower()
                lower_map.setdefault(k, []).append(v)
            has_variations = any(len(variants) > 1 for variants in lower_map.values())
            if has_variations:
                inconsistent_found = True
                st.warning(f"Column **`{col}`** contains inconsistent categorical entries (e.g. variations in casing/spacing).")

        if not inconsistent_found:
            st.success("No obvious categorical casing/spacing variations found.")

        # 3.3 Outlier Detection for user decision
        st.markdown("#### 🚨 3.3 Outlier Detection & User Decision Required")
        outliers_detected = pipeline.step_3_3_detect_outliers()
        
        if outliers_detected:
            outlier_rows = []
            for col, oinfo in outliers_detected.items():
                outlier_rows.append({
                    "Column": col,
                    "Z-Score Outliers": f"{oinfo['z_score']['count']} ({oinfo['z_score']['pct']}%)",
                    "Z-Score Thresholds": f"[{oinfo['z_score']['lower_threshold']}, {oinfo['z_score']['upper_threshold']}]",
                    "IQR Outliers": f"{oinfo['iqr']['count']} ({oinfo['iqr']['pct']}%)",
                    "IQR Bounds": f"[{oinfo['iqr']['lower_threshold']}, {oinfo['iqr']['upper_threshold']}]",
                })
            st.dataframe(pd.DataFrame(outlier_rows), use_container_width=True)
            
            st.markdown("""
            > **Outliers detected.**
            > Please select how you want to handle potential outliers. The agent will NOT remove outliers automatically without your selection.
            """)
            
            ocol1, ocol2, ocol3 = st.columns(3)
            with ocol1:
                if st.button("🛡️ [ Keep Outliers ]", use_container_width=True):
                    pipeline.step_3_execute_full_cleaning(outlier_decision="Keep Outliers")
                    st.rerun()
            with ocol2:
                if st.button("✂️ [ Remove using Z-Score ]", use_container_width=True):
                    pipeline.step_3_execute_full_cleaning(outlier_decision="Remove using Z-Score")
                    st.rerun()
            with ocol3:
                if st.button("📐 [ Remove using IQR ]", use_container_width=True):
                    pipeline.step_3_execute_full_cleaning(outlier_decision="Remove using IQR")
                    st.rerun()
        else:
            st.info("No numerical columns with sufficient observations for outlier detection.")
            if st.button("Execute Data Cleaning", type="primary"):
                pipeline.step_3_execute_full_cleaning(outlier_decision="Keep Outliers")
                st.rerun()

    elif step3.status == "COMPLETED":
        st.success(step3.summary)
        
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.write("**3.1 Duplicate Handling:**")
            st.json(step3.details["duplicate_results"])
            
            st.write(f"**3.3 Outlier Decision Applied:** `{step3.details['outlier_decision']}`")
            st.json(step3.details["outlier_results"])

        with col_c2:
            st.write("**3.2 Standardized Categorical Values:**")
            if step3.details["categorical_fixes"]:
                st.dataframe(pd.DataFrame(step3.details["categorical_fixes"]), use_container_width=True)
            else:
                st.write("None required.")

            st.write("**3.4 Invalid Entries Removed:**")
            if step3.details["invalid_entries"]:
                st.dataframe(pd.DataFrame(step3.details["invalid_entries"]), use_container_width=True)
            else:
                st.write("No impossible or logically invalid records detected.")

        render_step_df_preview(3)


# =============================================================================
# STEP 4 — NULL VALUE HANDLING
# =============================================================================
if step3.status == "COMPLETED" and pipeline.current_step >= 4:
    st.markdown("---")
    step4 = pipeline.steps[4]
    status_class = "badge-completed" if step4.status == "COMPLETED" else "badge-waiting"

    st.markdown(f"""
    ### 💧 STEP 4 — NULL VALUE HANDLING
    <span class="step-badge {status_class}">Status: {step4.status}</span>
    """, unsafe_allow_html=True)

    if step4.status == "NOT_STARTED":
        # Preview nulls
        null_counts = pipeline.current_df.isnull().sum()
        total_r = len(pipeline.current_df)
        null_pct = (null_counts / total_r * 100).round(2)
        null_df = pd.DataFrame({"Column": pipeline.current_df.columns, "Null Count": null_counts, "Null Percentage": null_pct})
        
        st.dataframe(null_df[null_df["Null Count"] > 0] if (null_counts > 0).any() else null_df.head(), use_container_width=True)
        
        st.caption("Columns with >= 40% nulls will be DROPPED. Remaining numerical nulls -> Median Imputation, Categorical -> Mode Imputation.")
        if st.button("🚀 Execute Null Value Handling", type="primary", key="btn_run_null"):
            pipeline.step_4_null_handling()
            st.rerun()

    elif step4.status == "COMPLETED":
        st.success(step4.summary)
        
        c_drop, c_imp = st.columns(2)
        with c_drop:
            st.write("**Dropped Columns (>= 40% Missing):**")
            if step4.details["dropped_columns"]:
                for dc in step4.details["dropped_columns"]:
                    st.error(f"❌ Dropped `{dc}` (Nulls >= 40%)")
            else:
                st.info("No columns exceeded 40% null threshold.")

        with c_imp:
            st.write("**Imputed Columns:**")
            if step4.details["imputed_records"]:
                st.dataframe(pd.DataFrame(step4.details["imputed_records"]), use_container_width=True)
            else:
                st.info("No remaining missing values required imputation.")

        st.metric("Remaining Null Values", f"{step4.details['remaining_nulls']}")
        render_step_df_preview(4)


# =============================================================================
# STEP 5 — ENCODING DECISION NOTE
# =============================================================================
if step4.status == "COMPLETED" and pipeline.current_step >= 5:
    st.markdown("---")
    step5 = pipeline.steps[5]
    status_class = "badge-completed" if step5.status == "COMPLETED" else "badge-waiting"

    st.markdown(f"""
    ### 🏷️ STEP 5 — ENCODING DECISION
    <span class="step-badge {status_class}">Status: {step5.status}</span>
    """, unsafe_allow_html=True)

    # Mandatory Hindi Note
    st.markdown("""
    <div class="hindi-note">
        💡 <b>Next Step: Encoding</b><br>
        Ab aap categorical columns ko numerical form mein convert kar sakte hain.<br>
        Available options: <b>One-Hot Encoding</b>, <b>Label Encoding</b>, <b>Both</b><br>
        Aap apne dataset aur model requirement ke according encoding method select/call kar sakte hain.
    </div>
    """, unsafe_allow_html=True)

    if step5.status == "NOT_STARTED":
        enc_option = st.radio(
            "Select Categorical Encoding Strategy:",
            options=["One-Hot Encoding", "Label Encoding", "Both"],
            index=0,
            help="One-Hot: pd.get_dummies; Label: Integer encoding; Both: Intelligent hybrid based on cardinality."
        )
        if st.button(f"⚙️ Apply {enc_option}", type="primary", key="btn_run_enc"):
            pipeline.step_5_encoding(strategy=enc_option)
            st.rerun()

    elif step5.status == "COMPLETED":
        st.success(step5.summary)
        if step5.details.get("encoded_columns"):
            st.write(f"**Encoded Columns:** {step5.details['encoded_columns']}")
            st.write(f"**Created Features ({len(step5.details['new_columns_created'])}):** {step5.details['new_columns_created'][:10]}")
        else:
            st.info("No categorical columns needed encoding.")

        render_step_df_preview(5)


# =============================================================================
# STEP 6 — STANDARD SCALING NOTE
# =============================================================================
if step5.status == "COMPLETED" and pipeline.current_step >= 6:
    st.markdown("---")
    step6 = pipeline.steps[6]
    status_class = "badge-completed" if step6.status == "COMPLETED" else "badge-waiting"

    st.markdown(f"""
    ### ⚖️ STEP 6 — FEATURE SCALING DECISION
    <span class="step-badge {status_class}">Status: {step6.status}</span>
    """, unsafe_allow_html=True)

    # Mandatory Hindi Note
    st.markdown("""
    <div class="hindi-note">
        💡 <b>Next Step: Feature Scaling</b><br>
        Ab aap <b>Standard Scaling</b> apply kar sakte hain.<br>
        Standard Scaling numerical features ko comparable scale par laata hai aur kuch ML algorithms ke performance ko improve kar sakta hai.<br>
        Aap ab <b>StandardScaler</b> ko call kar sakte hain.
    </div>
    """, unsafe_allow_html=True)

    if step6.status == "NOT_STARTED":
        st.caption("⚠️ Zero Data Leakage Guarantee: StandardScaler is fitted strictly on X_train during Step 8.")
        sc1, sc2 = st.columns(2)
        with sc1:
            if st.button("📐 [ Apply StandardScaler ]", use_container_width=True, type="primary"):
                pipeline.step_6_scaling_decision(decision="Apply StandardScaler")
                st.rerun()
        with sc2:
            if st.button("⏭️ [ Skip Scaling ]", use_container_width=True):
                pipeline.step_6_scaling_decision(decision="Skip Scaling")
                st.rerun()

    elif step6.status == "COMPLETED":
        st.success(step6.summary)
        render_step_df_preview(6)


# =============================================================================
# STEP 7 — ADVANCED AUTOMATED FEATURE ENGINEERING
# =============================================================================
if step6.status == "COMPLETED" and pipeline.current_step >= 7:
    st.markdown("---")
    step7 = pipeline.steps[7]
    status_class = "badge-completed" if step7.status == "COMPLETED" else "badge-waiting"

    st.markdown(f"""
    ### ⚙️ STEP 7 — ADVANCED AUTOMATED FEATURE ENGINEERING
    <span class="step-badge {status_class}">Status: {step7.status}</span>
    """, unsafe_allow_html=True)

    if step7.status == "NOT_STARTED":
        st.caption("Engine will automatically extract Date Signals, Skew Transformations, Ratios, Interactions, and Filter Redundant Collinear Features.")
        if st.button("🚀 Run Automated Feature Engineering", type="primary", key="btn_run_fe"):
            pipeline.step_7_feature_engineering()
            st.rerun()

    elif step7.status == "COMPLETED":
        st.success(step7.summary)
        rep = step7.details["report"]
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Original Features", rep["original_features"])
        m2.metric("New Features Created", rep["new_features_created"])
        m3.metric("Redundant Removed", rep["removed_redundant"])
        m4.metric("Final Model Features", rep["final_features"])

        st.write(f"**Sample Engineered Features:** {', '.join([f'`{e}`' for e in rep['examples']])}")
        render_step_df_preview(7)


# =============================================================================
# STEP 8 — TRAIN / TEST SPLIT
# =============================================================================
if step7.status == "COMPLETED" and pipeline.current_step >= 8:
    st.markdown("---")
    step8 = pipeline.steps[8]
    status_class = "badge-completed" if step8.status == "COMPLETED" else "badge-waiting"

    st.markdown(f"""
    ### ✂️ STEP 8 — TRAIN / TEST SPLIT
    <span class="step-badge {status_class}">Status: {step8.status}</span>
    """, unsafe_allow_html=True)

    if step8.status == "NOT_STARTED":
        test_pct = st.slider("Select Test Data Percentage:", min_value=10, max_value=40, value=20, step=5)
        st.caption(f"Default: 80% Training / 20% Testing, random_state=42. Scaler fit on X_train only.")
        if st.button("🚀 Perform Train-Test Split", type="primary", key="btn_run_split"):
            pipeline.step_8_train_test_split(test_size=test_pct/100.0, random_state=42)
            st.rerun()

    elif step8.status == "COMPLETED":
        st.success(step8.summary)
        c_tr, c_te = st.columns(2)
        c_tr.metric("Training Samples", f"{step8.details['train_samples']:,}")
        c_te.metric("Testing Samples", f"{step8.details['test_samples']:,}")
        
        st.write("**`X_train.head()` Preview:**")
        st.dataframe(step8.details["X_train_head"], use_container_width=True)
        render_step_df_preview(8)


# =============================================================================
# STEP 9 — MODEL TRAINING & BENCHMARKING
# =============================================================================
if step8.status == "COMPLETED" and pipeline.current_step >= 9:
    st.markdown("---")
    step9 = pipeline.steps[9]
    status_class = "badge-completed" if step9.status == "COMPLETED" else "badge-waiting"

    st.markdown(f"""
    ### 🏆 STEP 9 — MULTI-MODEL REGRESSION BENCHMARK
    <span class="step-badge {status_class}">Status: {step9.status}</span>
    """, unsafe_allow_html=True)

    if step9.status == "NOT_STARTED":
        st.caption("Will automatically benchmark up to 11 regression algorithms: Linear Regression, Ridge, Lasso, ElasticNet, DecisionTree, RandomForest, GradientBoosting, ExtraTrees, XGBoost, LightGBM, CatBoost.")
        if st.button("🚀 Train & Benchmark Models", type="primary", key="btn_run_models"):
            with st.spinner("Training and comparing candidate models..."):
                pipeline.step_9_model_training()
            st.rerun()

    elif step9.status == "COMPLETED":
        st.success(step9.summary)
        st.subheader("Model Leaderboard (Sorted by Adjusted R²)")
        st.dataframe(step9.details["benchmark_table"], use_container_width=True)
        
        st.info(f"🥇 **Champion Model Selected:** `{step9.details['best_model_name']}`")
        render_step_df_preview(9)


# =============================================================================
# STEP 10 — MODEL EVALUATION & RESIDUAL ANALYSIS
# =============================================================================
if step9.status == "COMPLETED" and pipeline.current_step >= 10:
    st.markdown("---")
    step10 = pipeline.steps[10]
    status_class = "badge-completed" if step10.status == "COMPLETED" else "badge-waiting"

    st.markdown(f"""
    ### 🎯 STEP 10 — FINAL MODEL EVALUATION
    <span class="step-badge {status_class}">Status: {step10.status}</span>
    """, unsafe_allow_html=True)

    if step10.status == "NOT_STARTED":
        if st.button("🚀 Evaluate Champion Model & Run Residual Analysis", type="primary", key="btn_run_eval"):
            pipeline.step_10_model_evaluation()
            st.rerun()

    elif step10.status == "COMPLETED":
        res = step10.details
        st.success(step10.summary)

        # Primary Metric Cards
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("R² Score", f"{res['r2_score']:.4f}")
        e2.metric("Adjusted R²", f"{res['adj_r2_score']:.4f}")
        e3.metric("MAE", f"{res['mae']:,.2f}")
        e4.metric("RMSE", f"{res['rmse']:,.2f}")

        # Evaluation Visuals
        pcol1, pcol2 = st.columns(2)
        with pcol1:
            st.write("**Actual vs Predicted Values:**")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(res["y_true"], res["y_pred"], alpha=0.6, color="#38bdf8", edgecolors="none")
            min_v = min(np.min(res["y_true"]), np.min(res["y_pred"]))
            max_v = max(np.max(res["y_true"]), np.max(res["y_pred"]))
            ax.plot([min_v, max_v], [min_v, max_v], color="#f43f5e", linestyle="--", linewidth=2)
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            ax.set_title(f"{res['best_model_name']} - Actual vs Predicted")
            st.pyplot(fig)
            plt.close(fig)

        with pcol2:
            st.write("**Residual Analysis (Residuals vs Predicted):**")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(res["y_pred"], res["residuals"], alpha=0.6, color="#a855f7", edgecolors="none")
            ax.axhline(0, color="#f43f5e", linestyle="--", linewidth=2)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Residual (Actual - Predicted)")
            ax.set_title("Residual Plot (Homoscedasticity Check)")
            st.pyplot(fig)
            plt.close(fig)

        st.write("**Predictions vs Actual Preview:**")
        st.dataframe(res["pred_vs_actual_preview"], use_container_width=True)

        render_step_df_preview(10)
