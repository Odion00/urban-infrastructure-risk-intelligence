
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.model_selection import StratifiedKFold, cross_validate

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef
)


# ==========================================
# PREPROCESSING PIPELINE
# ==========================================

def create_preprocessor(numerical_features, categorical_features):

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numeric_transformer, numerical_features),
            ("categorical", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor


# ==========================================
# CROSS-VALIDATION SETTINGS
# ==========================================

def get_cv_settings():

    cv = StratifiedKFold(
        n_splits=10,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "AUC": "roc_auc",
        "Accuracy": "accuracy",
        "F1": "f1",
        "Precision": "precision",
        "Recall": "recall",
        "MCC": "matthews_corrcoef"
    }

    return cv, scoring


# ==========================================
# RUN CROSS-VALIDATION EXPERIMENTS
# ==========================================

def evaluate_candidates(
    candidates,
    X_train,
    y_train,
    preprocessor,
    cv,
    scoring
):

    results = []

    for experiment_name, model, parameters in candidates:

        pipeline = Pipeline(steps=[
            ("preprocessing", preprocessor),
            ("classifier", model)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        result = {
            "Experiment": experiment_name
        }

        for metric in scoring:
            result[metric] = scores[f"test_{metric}"].mean()

        result.update(parameters)
        results.append(result)

    return pd.DataFrame(results)


# ==========================================
# MAIN MODEL TRAINING FUNCTION
# ==========================================

def run_model_training(data):

    print("\nMODEL TRAINING AND EVALUATION")
    print("=============================")

    # Obtain the prepared data.
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    numerical_features = data["numerical_features"]
    categorical_features = data["categorical_features"]

    # Create the preprocessing pipeline.
    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features
    )

    cv, scoring = get_cv_settings()

    # --------------------------------------
    # A. LOGISTIC REGRESSION
    # --------------------------------------

    print("\nLOGISTIC REGRESSION EXPERIMENTS")
    print("===============================")

    logistic_candidates = [
        (
            "C = 0.1",
            LogisticRegression(
                C=0.1,
                max_iter=1000,
                random_state=42
            ),
            {"C": 0.1}
        ),
        (
            "C = 1",
            LogisticRegression(
                C=1,
                max_iter=1000,
                random_state=42
            ),
            {"C": 1}
        ),
        (
            "C = 10",
            LogisticRegression(
                C=10,
                max_iter=1000,
                random_state=42
            ),
            {"C": 10}
        )
    ]

    logistic_results = evaluate_candidates(
        logistic_candidates,
        X_train,
        y_train,
        preprocessor,
        cv,
        scoring
    )

    print(logistic_results.to_string(index=False))

    best_logistic = logistic_results.loc[
        logistic_results["F1"].idxmax()
    ]

    print("\nBest Logistic Regression configuration:")
    print(f"C: {best_logistic['C']}")
    print(f"F1-score: {best_logistic['F1']:.3f}")

    # --------------------------------------
    # B. DECISION TREE
    # --------------------------------------

    print("\nDECISION TREE EXPERIMENTS")
    print("========================")

    tree_candidates = [
        (
            "Default",
            DecisionTreeClassifier(random_state=42),
            {"Max Depth": "Default"}
        ),
        (
            "Depth 10",
            DecisionTreeClassifier(
                max_depth=10,
                random_state=42
            ),
            {"Max Depth": 10}
        ),
        (
            "Depth 5",
            DecisionTreeClassifier(
                max_depth=5,
                random_state=42
            ),
            {"Max Depth": 5}
        ),
        (
            "Depth 3",
            DecisionTreeClassifier(
                max_depth=3,
                random_state=42
            ),
            {"Max Depth": 3}
        )
    ]

    tree_results = evaluate_candidates(
        tree_candidates,
        X_train,
        y_train,
        preprocessor,
        cv,
        scoring
    )

    print(tree_results.to_string(index=False))

    best_tree = tree_results.loc[
        tree_results["F1"].idxmax()
    ]

    print("\nBest Decision Tree configuration:")
    print(f"Maximum depth: {best_tree['Max Depth']}")
    print(f"F1-score: {best_tree['F1']:.3f}")

    # --------------------------------------
    # C. NEURAL NETWORK
    # --------------------------------------

    print("\nNEURAL NETWORK EXPERIMENTS")
    print("==========================")

    neural_candidates = [
        (
            "50 neurons, alpha 0.0001",
            MLPClassifier(
                hidden_layer_sizes=(50,),
                activation="relu",
                solver="adam",
                alpha=0.0001,
                random_state=42,
                max_iter=1000
            ),
            {"Hidden Neurons": 50, "Alpha": 0.0001}
        ),
        (
            "100 neurons, alpha 0.0001",
            MLPClassifier(
                hidden_layer_sizes=(100,),
                activation="relu",
                solver="adam",
                alpha=0.0001,
                random_state=42,
                max_iter=1000
            ),
            {"Hidden Neurons": 100, "Alpha": 0.0001}
        ),
        (
            "50 neurons, alpha 0.001",
            MLPClassifier(
                hidden_layer_sizes=(50,),
                activation="relu",
                solver="adam",
                alpha=0.001,
                random_state=42,
                max_iter=1000
            ),
            {"Hidden Neurons": 50, "Alpha": 0.001}
        )
    ]

    neural_results = evaluate_candidates(
        neural_candidates,
        X_train,
        y_train,
        preprocessor,
        cv,
        scoring
    )

    print(neural_results.to_string(index=False))

    best_neural = neural_results.loc[
        neural_results["F1"].idxmax()
    ]

    print("\nBest Neural Network configuration:")
    print(f"Hidden neurons: {best_neural['Hidden Neurons']}")
    print(f"Alpha: {best_neural['Alpha']}")
    print(f"F1-score: {best_neural['F1']:.3f}")

    # --------------------------------------
    # D. COMPARE THE THREE MODELS
    # --------------------------------------

    print("\nMODEL COMPARISON")
    print("================")

    comparison = pd.DataFrame([
        {
            "Model": "Logistic Regression",
            "Best F1": best_logistic["F1"]
        },
        {
            "Model": "Decision Tree",
            "Best F1": best_tree["F1"]
        },
        {
            "Model": "Neural Network",
            "Best F1": best_neural["F1"]
        }
    ])

    print(comparison.to_string(index=False))

    # --------------------------------------
    # E. TRAIN THE FINAL MODEL
    # --------------------------------------

    print("\nFINAL MODEL TRAINING")
    print("====================")

    # Decision Tree with maximum depth 3
    # was selected because it achieved the
    # highest cross-validation F1-score.

    final_model = Pipeline(steps=[
        ("preprocessing", create_preprocessor(
            numerical_features,
            categorical_features
        )),
        ("classifier", DecisionTreeClassifier(
            max_depth=3,
            random_state=42
        ))
    ])

    final_model.fit(X_train, y_train)

    print("Selected model: Decision Tree")
    print("Maximum depth: 3")
    print(f"Training records: {len(X_train)}")
    print("Final model trained successfully.")

    # --------------------------------------
    # F. INDEPENDENT TEST EVALUATION
    # --------------------------------------

    print("\nINDEPENDENT TEST EVALUATION")
    print("===========================")

    y_pred = final_model.predict(X_test)

    y_prob = final_model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    metrics = {
        "AUC": roc_auc_score(y_test, y_prob),
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred),
        "MCC": matthews_corrcoef(y_test, y_pred)
    }

    print("\nConfusion matrix:")
    print(cm)

    print("\nTest performance:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.3f}")

    # Return results for later visualisation.
    return {
        "logistic_results": logistic_results,
        "tree_results": tree_results,
        "neural_results": neural_results,
        "model_comparison": comparison,
        "final_model": final_model,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "confusion_matrix": cm,
        "metrics": metrics
    }
