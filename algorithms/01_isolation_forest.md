# 01. Isolation Forest（孤立森林）

- **類別**：非監督式異常偵測（樹狀集成）
- **適用套件**：`scikit-learn`

## 核心原理
透過隨機選擇特徵與切分值建立多棵孤立樹（Isolation Trees）。由於異常交易稀少且數值偏離主流分布，只需較少次切分就會被單獨隔離，因此**平均路徑長度越短，異常分數越高**。

## 針對 `creditcard.csv` 的重點
- **優點**：時間複雜度接近線性，適合 28 萬筆規模；對 `V1`–`V28` 與 `Amount` 的極端離群值穩健，**不需特徵縮放**。
- **缺點**：在極端不平衡（0.17%）下精確率通常不如監督式模型；對高維無關特徵較敏感。
- **建議用法**：作為非監督式基準線，或將輸出的異常分數作為特徵餵給 GBDT 模型。

## 關鍵超參數
| 參數 | 建議值 | 說明 |
| :--- | :--- | :--- |
| `n_estimators` | `200`–`300` | 樹的數量，越多分數越穩定 |
| `max_samples` | `256` 或 `512` | 每棵樹抽樣筆數，預設 `256` 即可兼顧速度與抗遮蔽（swamping） |
| `contamination` | `0.0017` | 預估異常比例（僅影響 `predict()` 閾值，不影響異常分數排序） |

## 精簡範例程式碼

```python
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report

# 1. 讀取並移除重複列，依時間順序切分（80/20）
df = pd.read_csv("creditcard.csv").drop_duplicates().sort_values("Time")
X = df.drop(columns=["Class"])
y = df["Class"]

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 2. 訓練 Isolation Forest（非監督式，不使用 y_train）
model = IsolationForest(
    n_estimators=200,
    max_samples=256,
    contamination=0.0017,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train)

# 3. 計算異常分數（值越大越異常）與評估指標
scores = -model.decision_function(X_test)
y_pred = (model.predict(X_test) == -1).astype(int)

print(f"PR-AUC : {average_precision_score(y_test, scores):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, scores):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
