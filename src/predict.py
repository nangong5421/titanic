import os
import json
import joblib
import pandas as pd
import torch
import argparse
from torch.utils.data import DataLoader

from src.data.load import load_titanic_data
from src.data.features import feature_engineering
from src.preprocess.schema import load_feature_schema
from src.datasets.tabular import TabularDataset
from src.models.mlp import TitanicMLP

def get_args():
    parser = argparse.ArgumentParser(description="Titanic Survival Prediction Inference")
    parser.add_argument("--run_dir", type=str, required=True, help="Path to the run directory containing artifacts")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--output", type=str, default="submission.csv")
    parser.add_argument("--split", type=str, choices=["test", "train"], default="test")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()

def main():
    args = get_args()
    
    with open(os.path.join(args.run_dir, "params.json"), "r") as f:
        train_params = json.load(f)
        
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        
    train_df, test_df = load_titanic_data(args.data_dir)
    df = test_df if args.split == "test" else train_df
    passenger_ids = df['PassengerId']
    
    df = feature_engineering(df, train_params['use_title'], train_params['use_deck'], train_params['use_family'])
    
    preprocessor = joblib.load(os.path.join(args.run_dir, "preprocessor.pkl"))
    schema = load_feature_schema(os.path.join(args.run_dir, "feature_schema.json"))
    
    X_proc = preprocessor.transform(df)
    
    num_len = len(schema['numeric_features'])
    X_num = X_proc[:, :num_len]
    X_cat = X_proc[:, num_len:]
    
    dataset = TabularDataset(X_num, X_cat)
    loader = DataLoader(dataset, batch_size=train_params['batch_size'], shuffle=False)
    
    hidden_dims = [int(d) for d in train_params['hidden_dims'].split(',')]
    model = TitanicMLP(
        num_len, 
        schema['categorical_vocab_sizes'], 
        train_params['emb_dim'], 
        hidden_dims, 
        train_params['dropout']
    ).to(device)
    
    model.load_state_dict(torch.load(os.path.join(args.run_dir, "model.pt"), map_location=device))
    model.eval()
    
    all_preds = []
    with torch.no_grad():
        for x_num, x_cat in loader:
            x_num, x_cat = x_num.to(device), x_cat.to(device)
            outputs = model(x_num, x_cat)
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).int().cpu().numpy().flatten()
            all_preds.extend(preds)
            
    submission = pd.DataFrame({
        "PassengerId": passenger_ids,
        "Survived": all_preds
    })
    submission.to_csv(args.output, index=False)
    print(f"Predictions saved to {args.output}")

if __name__ == "__main__":
    main()
