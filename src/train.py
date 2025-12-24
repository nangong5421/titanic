import os
import json
import logging
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from datetime import datetime

from src.config import get_args
from src.utils.seed import set_seed
from src.utils.logging import setup_logging
from src.utils.env_info import save_env_info
from src.utils.git_info import save_git_info
from src.data.download import download_and_extract
from src.data.load import load_titanic_data
from src.data.features import feature_engineering
from src.preprocess.pipeline import build_preprocessor
from src.preprocess.schema import save_feature_schema
from src.datasets.tabular import TabularDataset
from src.models.mlp import TitanicMLP

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for x_num, x_cat, y in loader:
        x_num, x_cat, y = x_num.to(device), x_cat.to(device), y.to(device)
        optimizer.zero_grad()
        outputs = model(x_num, x_cat)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for x_num, x_cat, y in loader:
            x_num, x_cat, y = x_num.to(device), x_cat.to(device), y.to(device)
            outputs = model(x_num, x_cat)
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)
    f1 = f1_score(all_labels, all_preds)
    return acc, auc, f1

def main():
    args = get_args()
    set_seed(args.seed)
    
    timestamp = datetime.now().strftime("%Y%m%d-%HH%MM%SS")
    run_dir = os.path.join(args.runs_dir, f"{timestamp}_{args.run_name}")
    os.makedirs(run_dir, exist_ok=True)
    
    logger = setup_logging(os.path.join(run_dir, "train.log"))
    logger.info(f"Starting run: {run_dir}")
    
    with open(os.path.join(run_dir, "params.json"), "w") as f:
        json.dump(vars(args), f, indent=4)
    save_env_info(os.path.join(run_dir, "env.json"))
    save_git_info(os.path.join(run_dir, "git.json"))
    
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")
    
    download_and_extract(args.download_url, args.data_dir)
    train_df, _ = load_titanic_data(args.data_dir)
    
    train_df = feature_engineering(train_df, args.use_title, args.use_deck, args.use_family)
    
    numeric_features = ['Age', 'Fare', 'SibSp', 'Parch']
    if args.use_family:
        numeric_features.append('FamilySize')
        
    categorical_features = ['Sex', 'Embarked', 'Pclass']
    if args.use_title:
        categorical_features.append('Title')
    if args.use_deck:
        categorical_features.append('Deck')
    if args.use_family:
        categorical_features.append('IsAlone')

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    cv_metrics = []
    
    X = train_df.drop('Survived', axis=1)
    y = train_df['Survived']
    
    hidden_dims = [int(d) for d in args.hidden_dims.split(',')]
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        logger.info(f"Fold {fold+1}/{args.folds}")
        
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        preprocessor = build_preprocessor(numeric_features, categorical_features, args.scaler)
        X_train_proc = preprocessor.fit_transform(X_train)
        X_val_proc = preprocessor.transform(X_val)
        
        num_len = len(numeric_features)
        X_train_num = X_train_proc[:, :num_len]
        X_train_cat = X_train_proc[:, num_len:]
        X_val_num = X_val_proc[:, :num_len]
        X_val_cat = X_val_proc[:, num_len:]
        
        cat_vocab_sizes = []
        for i, col in enumerate(categorical_features):
            vocab_size = len(preprocessor.named_transformers_['cat'].named_steps['encoder'].categories_[i])
            cat_vocab_sizes.append(vocab_size)
            
        train_ds = TabularDataset(X_train_num, X_train_cat, y_train.values)
        val_ds = TabularDataset(X_val_num, X_val_cat, y_val.values)
        
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        
        model = TitanicMLP(num_len, cat_vocab_sizes, args.emb_dim, hidden_dims, args.dropout).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        
        best_val_acc = 0
        patience_counter = 0
        
        for epoch in range(args.epochs):
            loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_acc, val_auc, val_f1 = evaluate(model, val_loader, device)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= args.early_stop_patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break
        
        logger.info(f"Fold {fold+1} Best Val Acc: {best_val_acc:.4f}")
        cv_metrics.append(best_val_acc)
        
    avg_cv_acc = np.mean(cv_metrics)
    std_cv_acc = np.std(cv_metrics)
    logger.info(f"CV Mean Accuracy: {avg_cv_acc:.4f} +/- {std_cv_acc:.4f}")
    
    logger.info("Training final model on all data...")
    preprocessor = build_preprocessor(numeric_features, categorical_features, args.scaler)
    X_all_proc = preprocessor.fit_transform(X)
    
    num_len = len(numeric_features)
    X_all_num = X_all_proc[:, :num_len]
    X_all_cat = X_all_proc[:, num_len:]
    
    cat_vocab_sizes = []
    for i, col in enumerate(categorical_features):
        vocab_size = len(preprocessor.named_transformers_['cat'].named_steps['encoder'].categories_[i])
        cat_vocab_sizes.append(vocab_size)
        
    final_ds = TabularDataset(X_all_num, X_all_cat, y.values)
    final_loader = DataLoader(final_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    
    model = TitanicMLP(num_len, cat_vocab_sizes, args.emb_dim, hidden_dims, args.dropout).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    for epoch in range(args.epochs):
        loss = train_one_epoch(model, final_loader, criterion, optimizer, device)
        if (epoch + 1) % 50 == 0:
            logger.info(f"Final Model Epoch {epoch+1}/{args.epochs}, Loss: {loss:.4f}")
            
    torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))
    joblib.dump(preprocessor, os.path.join(run_dir, "preprocessor.pkl"))
    save_feature_schema(os.path.join(run_dir, "feature_schema.json"), numeric_features, categorical_features, cat_vocab_sizes)
    
    metrics = {
        "cv_mean_acc": avg_cv_acc,
        "cv_std_acc": std_cv_acc,
        "cv_folds_acc": cv_metrics,
        "final_train_loss": loss
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
        
    logger.info(f"Run completed. Artifacts saved to {run_dir}")

if __name__ == "__main__":
    main()
