# 03. One-Class SVM（單類支援向量機）

- **類別**：半監督式異常偵測（邊界法）
- **適用套件**：`scikit-learn`

## 核心原理
僅使用正常樣本，透過核函數（如 RBF）將資料映射到高維特徵空間，尋找能以最大間隔將正常資料與原點分離的超平面。落於邊界之外的樣本即視為異常。

## 針對 `creditcard.csv` 的重點
- **優點**：能學習複雜的非線性正常交易邊界，對高維 PCA 特徵表現良好。
- **缺點**：標準 `OneClassSVM` 訓練複雜度約 $O(n^2 \sim n^3)$，直接跑 28 萬筆過慢；且對特徵尺度敏感，**必須縮放**。
- **建議用法**：在 28 萬筆資料上改用 **`Nystroem` 核近似 + `SGDOneClassSVM`**，速度可提升數十倍並保有非線性能力。

## 關鍵超參數
| 參數 | 建議值 | 說明 |
| :--- | :--- | :--- |
| `nu` | `0.002`–`0.01` | 訓練錯誤率上限與支持向量比例下限 |
| `n_components` | `300`–`500` | `Nystroem` 近似維度，越高越接近精確 RBF 核 |
| `gamma` | `0.01`–`0.1` | RBF 核寬度參數，控制邊界緊密程度 |

## 精簡範例程式碼

```python
import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

# 1. 讀取、去重並依時間切分
df = pd.read_csv("creditcard.csv").drop_duplicates().sort_values("Time")
X = df.drop(columns=["Class"])
y = df["Class"]

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 2. 僅使用正常交易訓練
X_train_normal = X_train[y_train == 0]

# 3. RobustScaler + RBF 核近似 + SGDOneClassSVM
pipe = Pipeline([
    ("scaler", RobustScaler()),
    ("kernel", Nystroem(kernel="rbf", gamma=0.05, n_components=300, random_state=42)),
    ("ocsvm", SGDOneClassSVM(nu=0.002, random_state=42)),
])
pipe.fit(X_train_normal)

# 4. 計算異常分數與評估
scores = -pipe.decision_function(X_test)
y_pred = (pipe.predict(X_test) == -1).astype(int)

print(f"PR-AUC : {average_precision_score(y_test, scores):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, scores):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
