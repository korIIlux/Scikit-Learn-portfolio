import pandas as pd
import joblib

from metrics import regression_metrics
from projects.house_price_prediction.utils import train_test_split_dataset

df = pd.read_csv("../datasets/interim/melb_interim.csv")

X = df.drop(columns=["Price"])
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split_dataset(X, y)

model = joblib.load("../artifacts/models/best_hist_gradient_boosting.pkl")

preds = model.predict(X_test)

results = regression_metrics(y_test, preds)

print("\nFinal Model Evaluation:")
for metric, value in results.items():
    print(f"{metric}: {value:.3f}")