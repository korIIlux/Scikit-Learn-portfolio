import pandas as pd
from matplotlib import pyplot as plt
from sklearn.inspection import permutation_importance


def plot_feature_importance(model_pipeline, feature_names):
    model = model_pipeline.named_steps["model"]

    importances = model.feature_importances_

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    plt.figure(figsize=(10, 6))
    plt.barh(importance_df["feature"], importance_df["importance"])
    plt.gca().invert_yaxis()
    plt.title("Feature Importance")
    plt.show()

    return importance_df


def permutation_importance_plot(model, X_test, y_test, feature_names):
    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42
    )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": result.importances_mean
    }).sort_values("importance", ascending=False)

    plt.figure(figsize=(10, 6))
    plt.barh(importance_df["feature"], importance_df["importance"])
    plt.gca().invert_yaxis()
    plt.title("Permutation Importance")
    plt.show()

    return importance_df