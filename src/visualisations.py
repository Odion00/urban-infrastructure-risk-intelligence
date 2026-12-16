
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.tree import plot_tree


# ==========================================
# PROJECT OUTPUT LOCATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ==========================================
# CREATE PROJECT VISUALISATIONS
# ==========================================

def create_visualisations(data, results):

    print("\nMODEL VISUALISATIONS")
    print("====================")

    # Retrieve data and trained model.
    X_test = data["X_test"]
    y_test = data["y_test"]

    final_model = results["final_model"]
    y_pred = results["y_pred"]

    # --------------------------------------
    # A. PERMUTATION FEATURE IMPORTANCE
    # --------------------------------------

    print("\nCalculating permutation feature importance...")

    importance_result = permutation_importance(
        final_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=42,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": importance_result.importances_mean,
        "Std": importance_result.importances_std
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nFeature importance ranking:")
    print(importance_df.to_string(index=False))

    # Save importance results as a CSV file.
    importance_df.to_csv(
        PROJECT_ROOT / "permutation_feature_importance.csv",
        index=False
    )

    # Create horizontal bar chart.
    plot_data = importance_df.sort_values(
        by="Importance",
        ascending=True
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        plot_data["Feature"],
        plot_data["Importance"],
        xerr=plot_data["Std"],
        capsize=4
    )

    plt.axvline(x=0, linestyle="--")

    plt.xlabel("Mean decrease in AUC")
    plt.ylabel("Input features")

    plt.title(
        "Permutation Feature Importance - Decision Tree"
    )

    plt.tight_layout()

    plt.savefig(
        PROJECT_ROOT / "permutation_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("Feature importance chart saved.")

    # --------------------------------------
    # B. CONFUSION MATRIX
    # --------------------------------------

    print("\nCreating confusion matrix...")

    cm = results["confusion_matrix"]

    plt.figure(figsize=(7, 6))

    plt.imshow(cm, interpolation="nearest")

    plt.title("Confusion Matrix - Decision Tree")

    plt.colorbar()

    class_labels = [
        "Non-failure (0)",
        "Failure (1)"
    ]

    plt.xticks(
        [0, 1],
        class_labels,
        rotation=15
    )

    plt.yticks(
        [0, 1],
        class_labels
    )

    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")

    for i in range(2):
        for j in range(2):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=16
            )

    plt.tight_layout()

    plt.savefig(
        PROJECT_ROOT / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("Confusion matrix saved.")

    # --------------------------------------
    # C. DECISION TREE VISUALISATION
    # --------------------------------------

    print("\nCreating Decision Tree diagram...")

    tree_model = final_model.named_steps["classifier"]

    feature_names = (
        final_model
        .named_steps["preprocessing"]
        .get_feature_names_out()
    )

    plt.figure(figsize=(22, 12))

    plot_tree(
        tree_model,
        feature_names=feature_names,
        class_names=["Non-failure", "Failure"],
        filled=True,
        rounded=True,
        fontsize=9
    )

    plt.title(
        "Urban Infrastructure Failure Risk - Decision Tree"
    )

    plt.tight_layout()

    plt.savefig(
        PROJECT_ROOT / "decision_tree_visualisation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("Decision Tree diagram saved.")

    # --------------------------------------
    # D. SEASONAL ERROR ANALYSIS
    # --------------------------------------

    print("\nSEASONAL MODEL ERROR ANALYSIS")
    print("=============================")

    season_errors = pd.DataFrame({
        "season": X_test["inspection_season"].to_numpy(),
        "actual": np.asarray(y_test),
        "predicted": np.asarray(y_pred)
    })

    season_errors["false_positive"] = (
        (season_errors["actual"] == 0) &
        (season_errors["predicted"] == 1)
    )

    season_errors["false_negative"] = (
        (season_errors["actual"] == 1) &
        (season_errors["predicted"] == 0)
    )

    season_summary = (
        season_errors
        .groupby("season")
        .agg(
            total_records=("actual", "size"),
            actual_failures=(
                "actual",
                lambda values: (values == 1).sum()
            ),
            false_positives=("false_positive", "sum"),
            false_negatives=("false_negative", "sum"),
            actual_non_failures=(
                "actual",
                lambda values: (values == 0).sum()
            )
        )
        .reset_index()
    )

    print(season_summary.to_string(index=False))

    print(
        "\nTotal false positives:",
        int(season_errors["false_positive"].sum())
    )

    print(
        "Total false negatives:",
        int(season_errors["false_negative"].sum())
    )

    print("\nAll visualisations completed.")

    return {
        "feature_importance": importance_df,
        "seasonal_errors": season_summary
    }
