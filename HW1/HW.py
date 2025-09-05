import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MaxList = []
MinList = []
MeanList = []
StdList = []

fig, axes = plt.subplots(10, 2, figsize = (10, 8))

for i in range(10):
    images = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
    gray_images = np.mean(images, axis=2).astype(np.uint8)

    axes[i, 0].imshow(images)
    axes[i, 0].set_title(f"Color Image {i}")
    axes[i, 0].axis('off')
    axes[i, 1].imshow(gray_images, cmap='gray')
    axes[i, 1].set_title(f"Gray Image {i}")
    axes[i, 1].axis('off')

    MaxList.append(np.max(gray_images, axis=(0, 1)))
    MinList.append(np.min(gray_images, axis=(0, 1)))
    MeanList.append(np.mean(gray_images, axis=(0, 1)))
    StdList.append(np.std(gray_images, axis=(0, 1)))
plt.tight_layout()  # 自動調整子圖間距，避免重疊
plt.show()

# 寫成字典型態，後面可以是 list 或 numpy array
d = {'Max': MaxList, 
     'Min': MinList,
     'Mean': MeanList,
     'Std': StdList
    }

# 以字典型態寫入xlsl檔案
df = pd.DataFrame(data=d)
df.to_excel(f'HW.xlsx')
