from sklearn.metrics import roc_auc_score, classification_report


def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
    else:
        auc = None

    print(classification_report(y_test, preds))
    print("ROC-AUC:", auc)