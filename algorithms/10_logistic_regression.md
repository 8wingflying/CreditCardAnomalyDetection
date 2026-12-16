# 10. Logistic Regression（邏輯斯迴歸）

- **類別**：監督式不平衡分類（線性機率模型）
- **適用套件**：`scikit-learn`

## 核心原理
將特徵的線性組合透過 Sigmoid 函數映射為 `[0, 1]` 的詐欺機率，並結合 L2 正則化與類別權重最小化加權對數損失（Weighted Log-Loss）。

## 針對 `creditcard.csv` 的重點
- **優點**：訓練與推論速度極快、可解釋性最高（權重係數直接對應 `V17`、`V14`、`V12`、`V10`、`V4` 等特徵的風險方向與強度），最適合作為監督式 Baseline 與風控合規基準。
- **缺點**：僅能擬合線性決策邊界，對非線性交互關係（如特定時段 × 小額測試交易）表達力不如樹模型；**必須進行特徵縮放**。
- **建議用法**：在 `Pipeline` 中以 `RobustScaler` 縮放特徵，並對 `Amount` 取 `log1p` 抑制右偏極端值。

## 關鍵超參數
| 參數 | 建議值 | 說明 |
| :--- | :--- | :--- |
| `C` | `0.01`–`1.0` | 正則化強度的倒數，越小正則化越強 |
| `class_weight` | `"balanced"` | 自動依類別比例加權，拉高少數類召回率 |
| `max_iter` | `1000` | 確保優化器（`lbfgs`）在 28 萬筆資料下完整收斂 |

## 精簡範例程式碼

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

# 1. 讀取、去重、金額對數轉換並依時間順序切分（80 / 20）
df = pd.read_csv("creditcard.csv").drop_duplicates().sort_values("Time")
X = df.drop(columns=["Class"]).copy()
X["Amount"] = np.log1p(X["Amount"])
y = df["Class"]

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 2. 建立縮放 + 邏輯斯迴歸 Pipeline
pipe = Pipeline([
    ("scaler", RobustScaler()),
    ("clf", LogisticRegression(
        C=0.1,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )),
])
pipe.fit(X_train, y_train)

# 3. 預測與評估
proba = pipe.predict_proba(X_test)[:, 1]
y_pred = (proba >= 0.5).astype(int)

print(f"PR-AUC : {average_precision_score(y_test, proba):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
