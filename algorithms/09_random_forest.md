# 09. Random Forest（隨機森林）

- **類別**：監督式不平衡分類（Bagging 樹狀集成）
- **適用套件**：`scikit-learn`

## 核心原理
透過自助抽樣（Bootstrap）與節點隨機特徵抽樣平行訓練大量決策樹，最後對所有樹的預測機率取平均，藉此顯著降低單棵樹的變異數與過擬合風險。

## 針對 `creditcard.csv` 的重點
- **優點**：對 `V28`、`V8`、`Amount` 的極端離群值高度容忍、不需縮放、超參數不敏感且能直接輸出特徵重要度（`feature_importances_`）。
- **缺點**：在 28 萬筆資料上訓練比 LightGBM 慢、模型體積較大；對極度不平衡資料需設定 `class_weight="balanced_subsample"`。
- **建議用法**：適度限制 `max_depth` 與 `min_samples_leaf`，可同時加快訓練並改善未見測試集的泛化能力。

## 關鍵超參數
| 參數 | 建議值 | 說明 |
| :--- | :--- | :--- |
| `n_estimators` | `200`–`300` | 決策樹數量，越多預測機率越平滑 |
| `max_depth` | `12`–`20` | 限制樹深度避免記憶雜訊並加速訓練 |
| `class_weight` | `"balanced_subsample"` | 每棵樹依各自抽樣樣本動態平衡正負權重 |
| `min_samples_leaf` | `2`–`5` | 避免葉節點僅含單一極端樣本 |

## 精簡範例程式碼

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report

# 1. 讀取、去重並依時間順序切分（80 / 20）
df = pd.read_csv("creditcard.csv").drop_duplicates().sort_values("Time")
X = df.drop(columns=["Class"])
y = df["Class"]

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 2. 訓練 Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=16,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

# 3. 預測與評估
proba = model.predict_proba(X_test)[:, 1]
y_pred = (proba >= 0.5).astype(int)

print(f"PR-AUC : {average_precision_score(y_test, proba):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
