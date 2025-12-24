import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer

class GroupImputer(BaseEstimator, TransformerMixin):
    def __init__(self, group_cols, target_col, strategy='median'):
        self.group_cols = group_cols
        self.target_col = target_col
        self.strategy = strategy
        self.group_values = None
        self.global_value = None

    def fit(self, X, y=None):
        if self.strategy == 'median':
            self.group_values = X.groupby(self.group_cols)[self.target_col].median()
            self.global_value = X[self.target_col].median()
        elif self.strategy == 'mean':
            self.group_values = X.groupby(self.group_cols)[self.target_col].mean()
            self.global_value = X[self.target_col].mean()
        return self

    def transform(self, X):
        X = X.copy()
        def fill_val(row):
            if pd.notnull(row[self.target_col]):
                return row[self.target_col]
            
            group_key = tuple(row[col] for col in self.group_cols)
            if group_key in self.group_values.index:
                val = self.group_values[group_key]
                if pd.notnull(val):
                    return val
            return self.global_value

        X[self.target_col] = X.apply(fill_val, axis=1)
        return X

def build_preprocessor(numeric_features, categorical_features, scaler_type='standard'):
    if scaler_type == 'standard':
        scaler = StandardScaler()
    elif scaler_type == 'robust':
        scaler = RobustScaler()
    else:
        scaler = 'passthrough'

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', scaler)
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    return preprocessor
