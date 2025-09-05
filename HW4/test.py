import torch
print("CUDA 可用？", torch.cuda.is_available())
print("GPU 數量：", torch.cuda.device_count())
print("MPS 可用？", hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
