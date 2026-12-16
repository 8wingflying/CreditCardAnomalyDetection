# 04. Autoencoder（自動編碼器）

- **類別**：半監督式異常偵測（深度學習重建誤差法）
- **適用套件**：`torch`（`pip install torch`）、`scikit-learn`

## 核心原理
透過編碼器（Encoder）將輸入壓縮至低維瓶頸層，再由解碼器（Decoder）重建回原維度。僅以**正常交易**訓練網路，使其學會正常交易的流形結構；遇到詐欺交易時無法準確還原，因而產生較高的**重建誤差（MSE）**。

## 針對 `creditcard.csv` 的重點
- **優點**：能捕捉 `V1`–`V28`、`Time`、`Amount` 之間的非線性交互關係；透過瓶頸維度控制壓縮強度，適合發現新型詐欺。
- **缺點**：對輸入縮放與極端離群值敏感，需搭配 `RobustScaler` 或 `StandardScaler`；訓練與調參成本高於傳統模型。
- **建議用法**：在驗證集上依 PR 曲線挑選最佳重建誤差閾值（例如正常樣本重建誤差的 P99.5）。

## 關鍵超參數
| 參數 | 建議值 | 說明 |
| :--- | :--- | :--- |
| 隱藏層結構 | `30 → 16 → 8 → 16 → 30` | 瓶頸層維度過大會失去壓縮異常的效果 |
| `lr` / `epochs` | `1e-3` / `20`–`40` | 搭配 Adam 優化器與 Early Stopping |
| `batch_size` | `512`–`1024` | 較大 batch 在 28 萬筆資料上訓練穩定且快速 |

## 精簡範例程式碼

```python
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)

# 1. 讀取、去重並依時間切分
df = pd.read_csv("creditcard.csv").drop_duplicates().sort_values("Time")
X = df.drop(columns=["Class"])
y = df["Class"]

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 2. 僅用正常交易做縮放與訓練
scaler = RobustScaler()
X_train_norm = scaler.fit_transform(X_train[y_train == 0])
X_test_s = scaler.transform(X_test)

loader = DataLoader(
    TensorDataset(torch.tensor(X_train_norm, dtype=torch.float32)),
    batch_size=512,
    shuffle=True,
)

# 3. 定義 Autoencoder
class Autoencoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 16), nn.ReLU(),
            nn.Linear(16, 8),   nn.ReLU(),
            nn.Linear(8, 16),   nn.ReLU(),
            nn.Linear(16, dim),
        )

    def forward(self, x):
        return self.net(x)

model = Autoencoder(X_train_norm.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

# 4. 訓練模型
model.train()
for epoch in range(20):
    for (batch,) in loader:
        optimizer.zero_grad()
        loss = criterion(model(batch), batch)
        loss.backward()
        optimizer.step()

# 5. 以測試集重建誤差（MSE）作為異常分數
model.eval()
with torch.no_grad():
    X_test_t = torch.tensor(X_test_s, dtype=torch.float32)
    recon = model(X_test_t)
    scores = ((recon - X_test_t) ** 2).mean(dim=1).numpy()

    X_tr_t = torch.tensor(X_train_norm, dtype=torch.float32)
    train_scores = ((model(X_tr_t) - X_tr_t) ** 2).mean(dim=1).numpy()

threshold = np.quantile(train_scores, 0.998)
y_pred = (scores > threshold).astype(int)

print(f"PR-AUC : {average_precision_score(y_test, scores):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, scores):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
