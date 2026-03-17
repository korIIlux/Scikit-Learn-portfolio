from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def get_baseline_model():
    return {
        "logreg": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        ),
        "rf": RandomForestClassifier(
            random_state=42,
        ),
        "gb": GradientBoostingClassifier(
            random_state=42,
        )
    }


def cross_validate_model(model, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="roc_auc",
    )

    return scores


def tune_gradient_boosting():
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", GradientBoostingClassifier(random_state=42)),
    ])

    param_grid = {
        "model__n_estimators": [50, 100, 150, 200],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "model__max_depth": [2, 3, 4, 5],
    }

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_grid,
        n_iter=100,
        cv=5,
        scoring="roc_auc",
        random_state=42,
        n_jobs=-1,
    )

    return search