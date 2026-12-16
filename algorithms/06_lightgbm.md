# 06. LightGBM（輕量級梯度提升決策樹）

- **類別**：監督式不平衡分類（Gradient Boosted Decision Trees）
- **適用套件**：`lightgbm`（`pip install lightgbm`）、`scikit-learn`

## 核心原理
基於直方圖（Histogram-based）特徵分箱與 **Leaf-wise**（最佳葉節點優先）生長策略的梯度提升樹。每輪迭代擬合前一輪的負梯度殘差，以極高速度逼近複雜非線性邊界。

## 針對 `creditcard.csv` 的重點
- **優點**：在 28 萬筆表格資料上訓練極快、PR-AUC 通常名列前茅，且不需對 `Amount` 或 `V1`–`V28` 做縮放。
- **缺點**：Leaf-wise 策略在正樣本極少（僅數百筆）時容易過擬合，需適度限制 `num_leaves`、`min_child_samples` 與正則化參數。
- **建議用法**：以 `scale_pos_weight`（或較保守的 `sqrt(負/正)`）處理 578:1 不平衡，並從訓練集切出時間驗證集做 Early Stopping。

## 關鍵超參數
| 參數 | 建議值 | 說明 |
| :--- | :--- | :--- |
| `num_leaves` | `15`–`31` | 控制單棵樹複雜度，避免小正樣本過擬合 |
| `learning_rate` | `0.03`–`0.05` | 搭配 `early_stopping` 控制收斂 |
| `scale_pos_weight` | 負樣本數 / 正樣本數 | 調整少數類（詐欺）損失權重 |
| `min_child_samples` | `30`–`100` | 葉節點最少樣本數，抑制雜訊切分 |

## 精簡範例程式碼

```python
import lightgbm as lgb
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report

# 1. 讀取、去重並依時間順序切分（訓練 / 驗證 / 測試 = 70 / 10 / 20）
df = pd.read_csv("creditcard.csv").drop_duplicates().sort_values("Time")
X = df.drop(columns=["Class"])
y = df["Class"]

n = len(df)
tr_end, val_end = int(n * 0.7), int(n * 0.8)
X_train, y_train = X.iloc[:tr_end], y.iloc[:tr_end]
X_val, y_val = X.iloc[tr_end:val_end], y.iloc[tr_end:val_end]
X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

# 2. 計算不平衡權重並訓練 LightGBM
scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

model = lgb.LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="average_precision",
    callbacks=[lgb.early_stopping(50, verbose=False)],
)

# 3. 預測詐欺機率與評估
proba = model.predict_proba(X_test)[:, 1]
y_pred = (proba >= 0.5).astype(int)

print(f"PR-AUC : {average_precision_score(y_test, proba):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
