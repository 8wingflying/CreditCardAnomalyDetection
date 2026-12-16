# 08. CatBoost（類別增強梯度提升樹）

- **類別**：監督式不平衡分類（Gradient Boosted Decision Trees）
- **適用套件**：`catboost`（`pip install catboost`）、`scikit-learn`

## 核心原理
採用**對稱決策樹（Oblivious Trees）**（同層所有節點共用相同切分特徵與閾值）搭配有序提升（Ordered Boosting），能有效減少預測偏移（Prediction Shift）並大幅提升抗過擬合能力。

## 針對 `creditcard.csv` 的重點
- **優點**：在極少正樣本（去重後僅 473 筆詐欺）下特別不容易過擬合；預設超參數表現即相當出色，且推論速度極快。
- **缺點**：CPU 訓練速度略慢於 LightGBM；記憶體占用略高。
- **建議用法**：直接開啟 `auto_class_weights="Balanced"` 與 `eval_metric="PRAUC"`，不需手動計算類別權重。

## 關鍵超參數
| 參數 | 建議值 | 說明 |
| :--- | :--- | :--- |
| `depth` | `5`–`6` | 對稱樹深度，通常 6 即可兼具精度與泛化 |
| `learning_rate` | `0.03`–`0.05` | 學習率，搭配 `early_stopping_rounds` |
| `auto_class_weights` | `"Balanced"` | 自動依類別頻率反比加權 |
| `eval_metric` | `"PRAUC"` | 以 PR-AUC 選擇最佳迭代輪數 |

## 精簡範例程式碼

```python
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report

# 1. 讀取、去重並依時間順序切分（70 / 10 / 20）
df = pd.read_csv("creditcard.csv").drop_duplicates().sort_values("Time")
X = df.drop(columns=["Class"])
y = df["Class"]

n = len(df)
tr_end, val_end = int(n * 0.7), int(n * 0.8)
X_train, y_train = X.iloc[:tr_end], y.iloc[:tr_end]
X_val, y_val = X.iloc[tr_end:val_end], y.iloc[tr_end:val_end]
X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

# 2. 訓練 CatBoost
model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.05,
    depth=6,
    auto_class_weights="Balanced",
    eval_metric="PRAUC",
    random_seed=42,
    verbose=False,
)
model.fit(
    X_train, y_train,
    eval_set=(X_val, y_val),
    early_stopping_rounds=50,
    use_best_model=True,
)

# 3. 預測與評估
proba = model.predict_proba(X_test)[:, 1]
y_pred = (proba >= 0.5).astype(int)

print(f"PR-AUC : {average_precision_score(y_test, proba):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
