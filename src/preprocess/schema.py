import json

def save_feature_schema(path, numeric_features, categorical_features, cat_vocab_sizes):
    schema = {
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "categorical_vocab_sizes": cat_vocab_sizes
    }
    with open(path, 'w') as f:
        json.dump(schema, f, indent=4)

def load_feature_schema(path):
    with open(path, 'r') as f:
        return json.load(f)
