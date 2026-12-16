# 02. Local Outlier Factor（LOF，局部離群因子）

- **類別**：半監督／非監督式異常偵測（密度法）
- **適用套件**：`scikit-learn`

## 核心原理
比較每個樣本與其 $k$ 個最近鄰居的**局部可達密度（Local Reachability Density）**。若某交易所在區域的密度明顯低於鄰居平均密度，代表它處於稀疏異常區，LOF 分數會顯著大於 1。

## 針對 `creditcard.csv` 的重點
- **優點**：能偵測局部偏移的異常點，不假設資料服從特定機率分布。
- **缺點**：基於距離計算，**必須先縮放 `Time` 與 `Amount`**；全量 28 萬筆計算 $k$ 近鄰耗時高，實務常對正常訓練集抽樣並開啟 `novelty=True`。
- **建議用法**：在驗證新交易時設定 `novelty=True`，僅用正常交易建立參考密度分布。

## 關鍵超參數
| 參數 | 建議值 | 說明 |
| :--- | :--- | :--- |
| `n_neighbors` | `20`–`50` | 近鄰數 $k$，太小易受雜訊影響，太大會失去局部敏感度 |
| `novelty` | `True` | 允許對未知測試集呼叫 `decision_function()` 與 `predict()` |
| `contamination` | `0.0017` | 異常比例閾值 |

## 精簡範例程式碼

```python
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

# 1. 讀取、去重並依時間切分
df = pd.read_csv("creditcard.csv").drop_duplicates().sort_values("Time")
X = df.drop(columns=["Class"])
y = df["Class"]

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 2. 僅取正常交易（並抽樣加速近鄰計算）與特徵縮放
X_train_normal = X_train[y_train == 0].sample(n=50_000, random_state=42)
scaler = RobustScaler()
X_train_s = scaler.fit_transform(X_train_normal)
X_test_s = scaler.transform(X_test)

# 3. 訓練 LOF（novelty 模式）
model = LocalOutlierFactor(
    n_neighbors=25,
    novelty=True,
    contamination=0.0017,
    n_jobs=-1,
)
model.fit(X_train_s)

# 4. 評估（取負號使分數越大代表越異常）
scores = -model.decision_function(X_test_s)
y_pred = (model.predict(X_test_s) == -1).astype(int)

print(f"PR-AUC : {average_precision_score(y_test, scores):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, scores):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
