import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# === 1) 讀取 & 清理資料 ===
data = pd.read_csv(r"D:\GitHub\NEAF\Pretrain\HW2_DataSet\dataset.csv")

# 統一欄名：去空白、保留原始大小寫以利顯示，但建立一個 lower 映射來抓欄位
orig_cols = list(data.columns)
data.columns = [c.strip() for c in data.columns]  # 去除前後空白
col_map = {c.lower(): c for c in data.columns}    # 小寫 -> 原欄名

# 嘗試以常見名稱對應欄位
x_key_candidates = ["runtime", "x"]
y_key_candidates = ["faults", "y"]

def pick_column(candidates):
    for k in candidates:
        if k in col_map:
            return col_map[k]
    raise KeyError(f"找不到欄位，請確認 CSV 欄名是否包含以下其一：{candidates}，目前欄名為：{data.columns.tolist()}")

x_col = pick_column(x_key_candidates)
y_col = pick_column(y_key_candidates)

# 丟掉缺失值
data = data[[x_col, y_col]].dropna()

# === 2) 切分資料集 ===
X = data[[x_col]]          # 2D
y = data[y_col]            # 1D
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# === 3) 建兩個模型：線性 & 多項式 ===
# 線性回歸（Baseline）
linreg = LinearRegression()
linreg.fit(X_train, y_train)
y_pred_lin = linreg.predict(X_test)
mse_lin = mean_squared_error(y_test, y_pred_lin)
r2_lin = r2_score(y_test, y_pred_lin)

# 多項式回歸（Nonlinear）
degree = 5  # 你可調整，如 2~6 試試
polyreg = make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression())
polyreg.fit(X_train, y_train)
y_pred_poly = polyreg.predict(X_test)
mse_poly = mean_squared_error(y_test, y_pred_poly)
r2_poly = r2_score(y_test, y_pred_poly)

print("=== Metrics ===")
print(f"[Linear]      MSE: {mse_lin:.6f} | R^2: {r2_lin:.6f}")
print(f"[Polynomial]  MSE: {mse_poly:.6f} | R^2: {r2_poly:.6f} (degree={degree})")

# === 4) 繪圖 ===
plt.figure(figsize=(8,5))

# 先畫測試點
plt.scatter(X_test, y_test, s=20, color='black', alpha=0.75, label='Test (Actual)')

# 產生平滑曲線輸入（要排序，且為 2D）
x_min = float(X[x_col].min())
x_max = float(X[x_col].max())
X_fit = np.linspace(x_min, x_max, 300).reshape(-1, 1)

# 線性回歸預測線
y_fit_lin = linreg.predict(X_fit)
plt.plot(X_fit, y_fit_lin, linewidth=2, label='Linear Fit')

# 多項式回歸預測線
y_fit_poly = polyreg.predict(X_fit)
plt.plot(X_fit, y_fit_poly, linewidth=3, label=f'Polynomial Fit (deg={degree})')

plt.title('Linear vs. Polynomial Regression')
plt.xlabel(x_col)
plt.ylabel(y_col)
plt.legend()
plt.tight_layout()
plt.show()
