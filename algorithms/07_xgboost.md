# 07. XGBoost（極限梯度提升樹）

- **類別**：監督式不平衡分類（Gradient Boosted Decision Trees）
- **適用套件**：`xgboost`（`pip install xgboost`）、`scikit-learn`

## 核心原理
結合一階與二階泰勒展開（梯度與 Hessian）並內建 L1／L2 葉權重正則化的梯度提升樹。採逐層（Depth-wise）或直方圖加速生長，在泛化穩定度與準確度上表現極為成熟。

## 針對 `creditcard.csv` 的重點
- **優點**：在詐欺偵測場景中 PR-AUC 與穩定性極佳，原生支援 `eval_metric="aucpr"` 與 `tree_method="hist"` 高速訓練，不需特徵縮放。
- **缺點**：極端 `scale_pos_weight` 可能讓輸出機率偏移（偏高），若要直接將輸出當成真實機率，建議額外做機率校準（Calibration）或微調分類閾值。
- **建議用法**：搭配 `max_depth=4~6`、`subsample=0.8` 與 `colsample_bytree=0.8` 提升泛化能力。

## 關鍵超參數
| 參數 | 建議值 | 說明 |
| :--- | :--- | :--- |
| `tree_method` | `"hist"` | 直方圖演算法，28 萬筆資料訓練速度大幅提升 |
| `max_depth` | `4`–`6` | 樹深度上限，避免過度切分少數正樣本 |
| `scale_pos_weight` | 負樣本數 / 正樣本數 | 平衡正負類梯度貢獻 |
| `eval_metric` | `"aucpr"` | 直接以 PR-AUC 作為早停監控指標 |

## 精簡範例程式碼

```python
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report
from xgboost import XGBClassifier

# 1. 讀取、去重並依時間順序切分（70 / 10 / 20）
df = pd.read_csv("creditcard.csv").drop_duplicates().sort_values("Time")
X = df.drop(columns=["Class"])
y = df["Class"]

n = len(df)
tr_end, val_end = int(n * 0.7), int(n * 0.8)
X_train, y_train = X.iloc[:tr_end], y.iloc[:tr_end]
X_val, y_val = X.iloc[tr_end:val_end], y.iloc[tr_end:val_end]
X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

# 2. 訓練 XGBoost（以 aucpr 作為早停依據）
scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

model = XGBClassifier(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    tree_method="hist",
    eval_metric="aucpr",
    early_stopping_rounds=50,
    random_state=42,
    n_jobs=-1,
)
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False,
)

# 3. 預測與評估
proba = model.predict_proba(X_test)[:, 1]
y_pred = (proba >= 0.5).astype(int)

print(f"PR-AUC : {average_precision_score(y_test, proba):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
