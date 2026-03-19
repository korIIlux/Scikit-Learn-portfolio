from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

categorical_features = [
    "type",
    "nameOrig_prefix",
    "nameDest_prefix",
]

binary_features = [
    "balance_mismatch",
    "orig_zero",
    "dest_zero",
]

numeric_features = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "nameOrig_freq",
    "nameDest_freq",
    "orig_delta",
    "dest_delta",
    "amount_ratio",
    "hour",
    "day",
]


def build_tree_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             categorical_features),
            ("bin", "passthrough", binary_features),
        ]
    )


def build_linear_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             categorical_features),
            ("bin", "passthrough", binary_features),
        ]
    )