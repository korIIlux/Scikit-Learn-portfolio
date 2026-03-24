import joblib
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.inspection import permutation_importance

model = joblib.load("../artifacts/models/best_hist_gradient_boosting.pkl")

df = pd.read_csv("../datasets/interim/melb_interim.csv")

X = df.drop(columns=["Price"])
y = df["Price"]

preprocessor = model.named_steps["preprocessor"]
regressor = model.named_steps["model"]

X_transformed = preprocessor.transform(X)

feature_names = preprocessor.get_feature_names_out()

result = permutation_importance(
    regressor,
    X_transformed,
    y,
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": result.importances_mean
})

importance_df = importance_df.sort_values("Importance", ascending=False)

top_features = importance_df.head(20)

plt.figure(figsize=(10, 8))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.gca().invert_yaxis()

plt.title("Top 20 Feature Importances")
plt.xlabel("Permutation Importance")

plt.tight_layout()

plt.savefig("reports/feature_importance.png")

plt.show()

importance_df.to_csv("reports/feature_importance.csv", index=False)

print("\nFeature importance saved successfully.")