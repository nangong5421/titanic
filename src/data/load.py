import pandas as pd
import os

def load_titanic_data(data_dir: str):
    raw_dir = os.path.join(data_dir, "raw")
    train_path = os.path.join(raw_dir, "train.csv")
    test_path = os.path.join(raw_dir, "test.csv")
    
    if not os.path.exists(train_path):
        train_path = os.path.join(raw_dir, "titanic", "train.csv")
        test_path = os.path.join(raw_dir, "titanic", "test.csv")
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(f"Data files not found in {data_dir}/raw or {data_dir}/raw/titanic. Please run download script first.")
        
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    return train_df, test_df
