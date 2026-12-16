import warnings
import json
from datetime import datetime
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.tree import plot_tree
from src.data_preparation import load_and_prepare_data
from src.model_training import run_model_training


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Infrastructure Risk Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM DASHBOARD DESIGN
# =====================================================

st.markdown("""
<style>

/* Main application background */
[data-testid="stAppViewContainer"] {
    background-color: #F3F6FA;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Header */
[data-testid="stHeader"] {
    background-color: transparent;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #102A43 0%,
        #173F5F 100%
    );
}

[data-testid="stSidebar"] * {
    color: #F1F5F9;
}

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background-color: #DCFCE7 !important;
}

[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: #166534 !important;
}
[data-testid="stSidebar"] hr {
    border-color: #45627D;
}

/* Main headings */
h1, h2, h3 {
    color: #102A43;
    font-weight: 700;
}

/* Hero section */
.hero {
    background: linear-gradient(
        120deg,
        #102A43,
        #1F5278
    );
    padding: 32px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero-label {
    color: #93C5FD;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    color: white;
    font-size: 32px;
    font-weight: 800;
    margin-top: 8px;
}

.hero-description {
    color: #DCE7F3;
    font-size: 15px;
    margin-top: 8px;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E2E8F0;
    padding: 18px;
    border-radius: 14px;
    box-shadow: 0 2px 8px rgba(16, 42, 67, 0.05);
}

/* Tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 8px;
}

[data-testid="stTabs"] button[role="tab"] {
    background-color: #E6EDF5;
    border-radius: 9px;
    padding: 10px 15px;
    color: #193A56;
    font-weight: 600;
}

[data-testid="stTabs"] button[aria-selected="true"] {
    background-color: #173F5F;
    color: white;
}

/* Buttons */
.stButton button,
.stDownloadButton button,
[data-testid="stFormSubmitButton"] button {
    background-color: #173F5F;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    padding: 9px 18px;
}

.stButton button:hover,
.stDownloadButton button:hover,
[data-testid="stFormSubmitButton"] button:hover {
    background-color: #245A83;
    color: white;
    border: none;
}

/* Tables and alerts */
[data-testid="stDataFrame"] {
    border-radius: 12px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

hr {
    border-color: #DCE5EF;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. DASHBOARD HEADER
# =====================================================

st.markdown(
    """
<div class="hero">
<div class="hero-label">MACHINE LEARNING • DATA ANALYTICS</div>
<div class="hero-title">🏙️ Infrastructure Risk Intelligence</div>
<div class="hero-description">
Urban Infrastructure Failure Prediction |
Model Evaluation | Predictive Analytics
</div>
</div>
""",
    unsafe_allow_html=True
)

# =====================================================
# 4. LOAD DATA AND TRAIN MODELS
# =====================================================

@st.cache_resource(show_spinner=False)
def load_trained_project():

    # Load and prepare the dataset.
    # Train and evaluate the three machine-learning models.

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)

        data = load_and_prepare_data()
        results = run_model_training(data)

    # Calculate permutation feature importance.
    importance_result = permutation_importance(
        results["final_model"],
        data["X_test"],
        data["y_test"],
        scoring="roc_auc",
        n_repeats=20,
        random_state=42,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": data["X_test"].columns,
        "Importance": importance_result.importances_mean,
        "Std": importance_result.importances_std
    }).sort_values(
        by="Importance",
        ascending=False
    )

    return data, results, importance_df


with st.spinner(
    "Preparing dataset and training machine-learning models..."
):

    try:
        data, results, importance_df = load_trained_project()

    except Exception as error:
        st.error(f"Project loading error: {error}")
        st.stop()


# =====================================================
# 5. PREPARE DASHBOARD VARIABLES
# =====================================================

df = data["cleaned_data"]

metrics = results["metrics"]

model_comparison = results["model_comparison"]

cm = results["confusion_matrix"]

final_model = results["final_model"]


# =====================================================
# 6. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 🏙️ Risk Intelligence")

    st.caption("PROJECT NAVIGATION")

    st.divider()

    st.markdown("""
    **Project information**

    - 456 original records
    - 10 predictive features
    - 3 machine-learning algorithms
    - 10-fold cross-validation
    - Independent test evaluation
    """)

    st.divider()

    st.success("Model successfully loaded")

    st.markdown("""
    **Selected model**

    Decision Tree

    **Maximum depth**

    3
    """)

    st.divider()

    st.caption(
        "Developed using Python, Pandas, "
        "Scikit-learn and Streamlit."
    )


# =====================================================
# 7. DASHBOARD NAVIGATION
# =====================================================

(
    overview_tab,
    dataset_tab,
    model_tab,
    feature_tab,
    tree_tab,
    prediction_tab
) = st.tabs([
    "📊 Overview",
    "🗂️ Dataset",
    "🤖 Models",
    "🔍 Features",
    "🌳 Decision Tree",
    "🎯 Prediction"
])


# =====================================================
# TAB 1: OVERVIEW
# =====================================================

with overview_tab:

    st.header("Project Overview")

    st.write(
        "A machine-learning application designed to "
        "analyse infrastructure measurements and "
        "predict the likelihood of failure."
    )

    # Performance metric cards.
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Accuracy",
        f"{metrics['Accuracy']:.1%}"
    )

    col3.metric(
        "F1-score",
        f"{metrics['F1-score']:.3f}"
    )

    col4.metric(
        "ROC-AUC",
        f"{metrics['AUC']:.3f}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Failure Distribution")

        class_counts = (
            df["failure"]
            .value_counts()
            .sort_index()
        )

        class_counts.index = [
            "Non-failure",
            "Failure"
        ]

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.bar(
            class_counts.index,
            class_counts.values,
            color=["#2563EB", "#0D9488"]
        )

        ax.set_ylabel("Number of Records")
        ax.set_title("Infrastructure Failure Distribution")

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    with right:

        st.subheader("Independent Test Results")

        performance = pd.DataFrame({
            "Metric": list(metrics.keys()),
            "Score": [
                f"{value:.3f}"
                for value in metrics.values()
            ]
        })

        st.dataframe(
            performance,
            hide_index=True,
            width="stretch"
        )

        st.info(
            "Selected final model: Decision Tree "
            "with maximum depth of 3."
        )

    st.divider()

    st.subheader("Project Summary")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        **Data preparation**

        - 456 observations retained.
        - 2 suspicious readings replaced with missing values.
        - 10 predictor features selected.
        - Missing values handled through preprocessing pipelines.
        """)

    with col2:

        st.markdown("""
        **Model development**

        - Logistic Regression.
        - Decision Tree.
        - Neural Network.
        - Stratified 10-fold cross-validation.
        - Independent test evaluation.
        """)

    st.warning(
        "Some Neural Network experiments reached the "
        "maximum of 1,000 iterations without convergence. "
        "Interpret their results with caution."
    )


# =====================================================
# TAB 2: DATASET EXPLORER
# =====================================================

with dataset_tab:

    st.header("Dataset Explorer")

    st.write(
        "Explore the cleaned infrastructure records."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])

    col2.metric("Columns", df.shape[1])

    col3.metric(
        "Missing Values",
        int(df.isna().sum().sum())
    )

    st.divider()

    st.subheader("Explore Records")

    selected_columns = st.multiselect(
        "Select columns",
        options=df.columns.tolist(),
        default=df.columns.tolist()
    )

    if selected_columns:

        st.dataframe(
            df[selected_columns],
            width="stretch",
            height=350
        )

    else:

        st.info("Please select at least one column.")

    st.download_button(
        "⬇️ Download Cleaned Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="urbandata_cleaned.csv",
        mime="text/csv"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Missing Values")

        missing = (
            df.isna()
            .sum()
            .sort_values(ascending=False)
        )

        st.bar_chart(missing)

    with right:

        st.subheader("Dataset Statistics")

        st.dataframe(
            df.describe(include="all").transpose(),
            width="stretch",
            height=350
        )


# =====================================================
# TAB 3: MODEL PERFORMANCE
# =====================================================

with model_tab:

    st.header("Model Performance")

    st.write(
        "Compare the classification algorithms using "
        "their best cross-validation results."
    )

    st.subheader("Model Comparison")

    comparison_chart = model_comparison.set_index("Model")[
        "Best F1"
    ]

    st.bar_chart(comparison_chart)

    st.dataframe(
        model_comparison,
        hide_index=True,
        width="stretch"
    )

    st.info(
        "The Decision Tree achieved the highest "
        "cross-validation F1-score, although the "
        "difference between the three models was very small."
    )

    st.divider()

    st.subheader("Independent Test Metrics")

    metric_names = list(metrics.keys())

    for start in range(0, len(metric_names), 3):

        columns = st.columns(3)

        for column, metric in zip(
            columns,
            metric_names[start:start + 3]
        ):

            column.metric(
                metric,
                f"{metrics[metric]:.3f}"
            )

    st.divider()

    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots(figsize=(7, 5))

    image = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    ax.set_title("Decision Tree Confusion Matrix")

    fig.colorbar(image, ax=ax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels([
        "Non-failure",
        "Failure"
    ])

    ax.set_yticklabels([
        "Non-failure",
        "Failure"
    ])

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    for i in range(2):

        for j in range(2):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="black",
                fontsize=16
            )

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "80 true negatives, 6 false positives, "
        "7 false negatives and 43 true positives."
    )


# =====================================================
# TAB 4: FEATURE IMPORTANCE
# =====================================================

with feature_tab:

    st.header("Feature Importance")

    st.write(
        "Explore how much each predictor contributes "
        "to the model's test-set performance."
    )

    plot_data = importance_df.sort_values(
        by="Importance",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        plot_data["Feature"],
        plot_data["Importance"],
        xerr=plot_data["Std"],
        capsize=4,
        color="#2563EB"
    )

    ax.axvline(
        x=0,
        linestyle="--",
        color="#64748B"
    )

    ax.set_xlabel("Mean Decrease in ROC-AUC")
    ax.set_ylabel("Predictor")
    ax.set_title("Permutation Feature Importance")

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Feature Ranking")

    st.dataframe(
        importance_df,
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        "⬇️ Download Feature Importance",
        data=importance_df.to_csv(index=False).encode("utf-8"),
        file_name="permutation_feature_importance.csv",
        mime="text/csv"
    )

    st.caption(
        "Feature importance measures model reliance, "
        "not causation. Error bars show variation across "
        "20 permutations."
    )


# =====================================================
# TAB 5: DECISION TREE
# =====================================================

with tree_tab:

    st.header("Decision Tree Visualisation")

    st.write(
        "Inspect the decision rules learned by "
        "the selected Decision Tree."
    )

    tree_model = final_model.named_steps["classifier"]

    feature_names = (
        final_model
        .named_steps["preprocessing"]
        .get_feature_names_out()
    )

    fig, ax = plt.subplots(figsize=(22, 12))

    plot_tree(
        tree_model,
        feature_names=feature_names,
        class_names=[
            "Non-failure",
            "Failure"
        ],
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax
    )

    ax.set_title(
        "Urban Infrastructure Failure Risk",
        fontsize=16
    )

    fig.tight_layout()

    st.pyplot(fig, width="stretch")

    plt.close(fig)

    st.caption(
        "The final Decision Tree was trained using "
        "320 development records with a maximum depth of 3."
    )


# =====================================================
# TAB 6: INTERACTIVE PREDICTION
# =====================================================

with prediction_tab:

    st.header("Infrastructure Failure Prediction")

    st.write(
        "Enter infrastructure measurements to receive "
        "a prediction from the trained Decision Tree."
    )

    st.warning(
        "This is an educational predictive model, not "
        "a validated infrastructure safety assessment. "
        "Use measurements within the training data ranges."
    )

    numerical_features = data["numerical_features"]

    categorical_features = data["categorical_features"]

    prediction_values = {}

    with st.form("prediction_form"):

        st.subheader("1. Infrastructure Measurements")

        numerical_columns = st.columns(2)

        for index, feature in enumerate(numerical_features):

            series = data["X_train"][feature].dropna()

            minimum = float(series.min())
            maximum = float(series.max())
            default = float(series.median())

            step = (
                (maximum - minimum) / 100
                if maximum > minimum
                else 0.01
            )

            with numerical_columns[index % 2]:

                prediction_values[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=step,
                    format="%.4f"
                )

        st.divider()

        st.subheader("2. Inspection Information")

        categorical_columns = st.columns(2)

        for index, feature in enumerate(categorical_features):

            choices = sorted(
                data["X_train"][feature]
                .dropna()
                .unique()
                .tolist()
            )

            with categorical_columns[index % 2]:

                prediction_values[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    choices
                )

        submitted = st.form_submit_button(
            "🔍 Predict Infrastructure Risk",
            width="stretch"
        )

    # Process the submitted prediction.
    if submitted:

        input_df = pd.DataFrame(
            [prediction_values],
            columns=data["features"]
        )

        prediction = int(
            final_model.predict(input_df)[0]
        )

        failure_score = float(
            final_model.predict_proba(input_df)[0, 1]
        )

        st.session_state["prediction_result"] = {
            "inputs": prediction_values.copy(),
            "prediction": prediction,
            "failure_score": failure_score,
            "created_at": datetime.now().astimezone().isoformat(
                timespec="seconds"
            )
        }

    # Keep the most recent prediction visible.
    report = st.session_state.get("prediction_result")

    if report is not None:

        st.divider()

        st.subheader("Prediction Result")

        result_col, score_col = st.columns(2)

        with result_col:

            if report["prediction"] == 1:

                st.error("FAILURE LIKELY")

                st.markdown(
                    "The trained model classifies this "
                    "record as a likely failure."
                )

            else:

                st.success("NON-FAILURE")

                st.markdown(
                    "The trained model classifies this "
                    "record as a non-failure."
                )

        with score_col:

            st.metric(
                "Model Failure Score",
                f"{report['failure_score']:.1%}"
            )

        st.caption(
            "The model's probability output has not been calibrated. "
            "It is not a verified real-world failure probability."
        )

        st.divider()

        st.subheader("Input Measurement Summary")

        readable_inputs = pd.DataFrame({
            "Measurement": [
                name.replace("_", " ").title()
                for name in report["inputs"].keys()
            ],
            "Entered Value": [
                value
                for value in report["inputs"].values()
            ]
        })

        st.dataframe(
            readable_inputs,
            hide_index=True,
            width="stretch"
        )

        # Prepare downloadable prediction report.
        report_row = {
            "Prediction": (
                "Failure likely"
                if report["prediction"] == 1
                else "Non-failure"
            ),
            "Model Failure Score": report["failure_score"],
            "Prediction Date": report["created_at"],
            **report["inputs"]
        }

        report_df = pd.DataFrame([report_row])

        json_report = json.dumps(
            report_row,
            indent=4
        )

        download_col1, download_col2 = st.columns(2)

        with download_col1:

            st.download_button(
                "⬇️ Download CSV Report",
                data=report_df.to_csv(index=False).encode("utf-8"),
                file_name="infrastructure_prediction_report.csv",
                mime="text/csv",
                width="stretch"
            )

        with download_col2:

            st.download_button(
                "⬇️ Download JSON Report",
                data=json_report,
                file_name="infrastructure_prediction_report.json",
                mime="application/json",
                width="stretch"
            )

        if st.button("Clear Prediction"):

            del st.session_state["prediction_result"]

            st.rerun()


# =====================================================
# 8. FOOTER
# =====================================================

st.divider()

st.markdown(
    "<div style='text-align:center; color:#64748B; "
    "font-size:12px;'>"
    "Urban Infrastructure Risk Intelligence "
    "| Built with Python, Scikit-learn and Streamlit"
    "</div>",
    unsafe_allow_html=True
)
