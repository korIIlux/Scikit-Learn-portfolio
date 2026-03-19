from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, roc_auc_score


def calculate_metrics(y_true, y_pred, y_proba):
    return {
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
    }