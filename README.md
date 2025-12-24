# Titanic Survival Prediction (PyTorch)

這個專案使用 PyTorch 建立一個 MLP 模型來預測 Titanic 乘客的存活率。包含完整的資料自動化、特徵工程、交叉驗證與實驗管理。

## 快速開始

### 1. 安裝依賴

```bash
pip install -r requirements.txt
```

### 2. 訓練模型

執行訓練腳本會自動下載資料、進行特徵工程、執行 5-fold 交叉驗證，並在所有資料上訓練最終模型。

```bash
python -m src.train --run_name titanic_mlp_v1
```

訓練產出的 artifacts 會保存在 `runs/<TIMESTAMP>_titanic_mlp_v1/` 目錄下。

### 3. 進行推論

使用訓練好的模型對測試集進行預測：

```bash
python -m src.predict --run_dir runs/<YOUR_RUN_DIR> --output submission.csv
```

## 專案架構

- `src/data/`: 資料下載與載入
- `src/preprocess/`: sklearn 前處理流水線
- `src/models/`: PyTorch MLP 模型架構
- `src/utils/`: 種子設定、日誌、環境資訊等工具
- `runs/`: 存放每次實驗的參數、指標、模型與日誌

## 實驗產出 (Artifacts)

每次執行 `train` 都會產生以下檔案：
- `params.json`: 訓練參數快照
- `metrics.json`: CV 指標與最終訓練指標
- `model.pt`: PyTorch 模型權重
- `preprocessor.pkl`: sklearn 前處理器
- `feature_schema.json`: 特徵欄位與類別資訊
- `env.json`: 執行環境資訊
- `git.json`: Git 版本資訊
- `train.log`: 訓練過程日誌

## 參數說明

可以使用 `python -m src.train --help` 查看所有可用參數，包括：
- `--folds`: 交叉驗證折數 (預設 5)
- `--epochs`: 訓練輪數 (預設 200)
- `--lr`: 學習率 (預設 1e-3)
- `--hidden_dims`: MLP 隱藏層維度 (預設 "128,64")
- `--scaler`: 數值特徵縮放方式 (standard/robust)
