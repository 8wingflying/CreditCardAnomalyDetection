# 05. Gaussian Mixture Model（GMM，高斯混合模型）

- **類別**：半監督式異常偵測（機率密度法）
- **適用套件**：`scikit-learn`

## 核心原理
假設正常交易分布由 $K$ 個多變量高斯分布混合而成，透過 EM 演算法估計各群組的權重、均值與共變異矩陣。推論時計算每筆交易的**對數似然（Log-Likelihood）**，機率密度極低者即判定為異常。

## 針對 `creditcard.csv` 的重點
- **優點**：`V1`–`V28` 為正交連續 PCA 特徵，GMM 能有效擬合多峰正常消費群體（如日間／夜間、小額／大額），且推論極快、分數具機率意義。
- **缺點**：對極端離群值較敏感，建議對 `Amount` 做 `log1p` 並以 `RobustScaler` 縮放；`n_components` 需透過 BIC/AIC 或驗證集調整。
- **建議用法**：設定 `reg_covar=1e-4` 防止共變異矩陣奇異，並以負對數似然（`-score_samples`）作為異常分數。

## 關鍵超參數
| 參數 | 建議值 | 說明 |
| :--- | :--- | :--- |
| `n_components` | `3`–`8` | 高斯分群數量，可用 BIC 挑選 |
| `covariance_type` | `"full"` 或 `"diag"` | `"full"` 表達力最強；`"diag"` 速度更快且不易過擬合 |
| `reg_covar` | `1e-4` | 共變異對角線正則項，提升數值穩定性 |

## 精簡範例程式碼

```python
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler

# 1. 讀取、去重並依時間切分
df = pd.read_csv("creditcard.csv").drop_duplicates().sort_values("Time")
X = df.drop(columns=["Class"]).copy()
X["Amount"] = np.log1p(X["Amount"])  # 緩和金額高度右偏
y = df["Class"]

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 2. 僅用正常交易做縮放與擬合
scaler = RobustScaler()
X_train_norm = scaler.fit_transform(X_train[y_train == 0])
X_test_s = scaler.transform(X_test)

gmm = GaussianMixture(
    n_components=5,
    covariance_type="full",
    reg_covar=1e-4,
    random_state=42,
)
gmm.fit(X_train_norm)

# 3. 以負對數似然作為異常分數（越大越異常）
scores = -gmm.score_samples(X_test_s)
train_scores = -gmm.score_samples(X_train_norm)
threshold = np.quantile(train_scores, 0.998)
y_pred = (scores > threshold).astype(int)

print(f"PR-AUC : {average_precision_score(y_test, scores):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, scores):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
