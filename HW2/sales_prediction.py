# 匯入所需的套件
import numpy as np                      # 用於數值與陣列處理
import pandas as pd                    # 用於資料讀取與處理
import matplotlib.pyplot as plt        # 用於資料視覺化
from sklearn.preprocessing import PolynomialFeatures  # 建立多項式特徵
from sklearn.linear_model import LinearRegression     # 線性回歸模型

# 讀取銷售資料集（CSV 檔）
yearly_sales_data = pd.read_csv(R'D:\NEAF實驗室\碩0暑假課程\分析組課程\2025.7.18\w2\salesdata.csv')

# your code
# --- 清理/準備資料 ---
# 確保欄位型別正確
yearly_sales_data['DayOfWeek'] = pd.to_numeric(yearly_sales_data['DayOfWeek'], errors='coerce')
yearly_sales_data['Sales'] = pd.to_numeric(yearly_sales_data['Sales'], errors='coerce')

# 去除缺失值、僅保留星期 1~7
yearly_sales_data = yearly_sales_data.dropna(subset=['DayOfWeek', 'Sales'])
yearly_sales_data = yearly_sales_data[(yearly_sales_data['DayOfWeek'] >= 1) & (yearly_sales_data['DayOfWeek'] <= 7)]

# 特徵與標籤
X = yearly_sales_data[['DayOfWeek']].values  # shape (n_samples, 1)
y = yearly_sales_data['Sales'].values        # shape (n_samples, )

# --- 建立與訓練模型（多項式回歸：先做多項式轉換，再線性回歸） ---
# 你可以依資料曲線複雜度調整 degree（常見 2~4）
poly = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)

#（可選）查看訓練 R^2
r2 = model.score(X_poly, y)
print(f"Training R^2: {r2:.4f}")



# 預測一週（星期一到星期日）的銷售金額
# 計算每星期幾的實際平均銷售金額
X_week = np.arange(1, 8).reshape(-1, 1)        # 建立 1~7（代表星期一到日）的一維列向量
X_week_poly = poly.transform(X_week)          # 套用相同的多項式轉換器
y_week_pred = model.predict(X_week_poly)      # 使用訓練好的模型進行預測

# 計算每星期幾的實際平均銷售金額
weekly_sales_avg = yearly_sales_data.groupby('DayOfWeek')['Sales'].mean().reset_index()

# 繪圖：實際平均 vs 預測銷售金額（按星期幾）
plt.figure(figsize=(10, 6))
plt.plot(weekly_sales_avg['DayOfWeek'], weekly_sales_avg['Sales'], 'bo-', label='Average Actual Sales')  # 藍點線：實際平均
plt.plot(X_week, y_week_pred, 'ro-', label='Predicted Sales')# 紅點線：預測結果

# 圖表標題
plt.title('Average Actual vs Predicted Sales by Day of the Week')  

plt.xlabel('Day of the Week')                                       # X 軸：星期幾
plt.xticks(np.arange(1, 8), ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])  # 對應的星期文字
plt.ylabel('Sales')                                                 # Y 軸：銷售金額

plt.legend()                                                        # 顯示圖例
plt.show()                                                          # 顯示圖形
