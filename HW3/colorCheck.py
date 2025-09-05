import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. 讀取輸入影像 (BGR 格式)
input_img2 = cv2.imread(r'input\cropHSV_blue.jpg', -1)

# 2. 設定 HSV 閾值範圍
lower_bound2 = np.array([70, 100, 30])
upper_bound2 = np.array([180, 255, 255])

# 3. 建立遮罩 (inRange)
mask2 = cv2.inRange(input_img2, lower_bound2, upper_bound2)

# 4. 形態學操作：膨脹 + 侵蝕
kernel = np.ones((7, 7), np.uint8)

dilated_mask2 = cv2.dilate(mask2, kernel, iterations=1)
eroded_mask2 = cv2.erode(dilated_mask2, kernel, iterations=1)

# 5. 出圖：並排顯示 4 張影像
plt.figure(figsize=(16,4))

plt.subplot(1,4,1)
plt.title("Original")
plt.imshow(cv2.cvtColor(input_img2, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1,4,2)
plt.title("Mask")
plt.imshow(mask2, cmap='gray')
plt.axis("off")

plt.subplot(1,4,3)
plt.title("Dilated")
plt.imshow(dilated_mask2, cmap='gray')
plt.axis("off")

plt.subplot(1,4,4)
plt.title("Eroded")
plt.imshow(eroded_mask2, cmap='gray')
plt.axis("off")

plt.tight_layout()
plt.show()
