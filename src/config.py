import argparse

def get_args():
    parser = argparse.ArgumentParser(description="Titanic Survival Prediction Training")
    
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--runs_dir", type=str, default="runs")
    parser.add_argument("--run_name", type=str, default="titanic_mlp")
    parser.add_argument("--download_url", type=str, default="https://homl.info/titanic.tgz")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--hidden_dims", type=str, default="128,64")
    parser.add_argument("--emb_dim", type=int, default=16)
    parser.add_argument("--early_stop_patience", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=0)
    
    parser.add_argument("--use_title", action="store_true", default=True)
    parser.add_argument("--use_deck", action="store_true", default=True)
    parser.add_argument("--use_family", action="store_true", default=True)
    parser.add_argument("--scaler", type=str, choices=["standard", "robust", "none"], default="standard")
    
    return parser.parse_args()
