# train_cifar10_cnn.py
import os
import math
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Apple Silicon
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

class AvgMeter:
    def __init__(self):
        self.sum = 0.0
        self.n = 0
    def update(self, val, k=1):
        self.sum += float(val) * k
        self.n += k
    @property
    def avg(self):
        return self.sum / max(1, self.n)

# ---------- Model ----------
def conv3x3(in_c, out_c):
    return nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)

class CIFAR_CNN(nn.Module):
    def __init__(self, num_classes=10, dropout_p=0.2):
        super().__init__()
        act = nn.ReLU(inplace=True)

        self.block1 = nn.Sequential(
            conv3x3(3, 64), nn.BatchNorm2d(64), act,
            conv3x3(64, 64), nn.BatchNorm2d(64), act,
            nn.MaxPool2d(2)  # 32 -> 16
        )
        self.block2 = nn.Sequential(
            conv3x3(64, 128), nn.BatchNorm2d(128), act,
            conv3x3(128, 128), nn.BatchNorm2d(128), act,
            nn.MaxPool2d(2)  # 16 -> 8
        )
        self.block3 = nn.Sequential(
            conv3x3(128, 256), nn.BatchNorm2d(256), act,
            conv3x3(256, 256), nn.BatchNorm2d(256), act,
            nn.MaxPool2d(2)  # 8 -> 4
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_p)
        self.fc = nn.Linear(256, num_classes)

        # Kaiming init
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.block1(x)     # (B,64,16,16)
        x = self.block2(x)     # (B,128,8,8)
        x = self.block3(x)     # (B,256,4,4)
        x = self.gap(x)        # (B,256,1,1)
        x = x.flatten(1)       # (B,256)
        x = self.dropout(x)
        x = self.fc(x)         # (B,10)
        return x

def main():
    device = get_device()
    print(f"使用裝置：{device}")

    # ----- Data -----
    cifar10_mean = (0.4914, 0.4822, 0.4465)
    cifar10_std  = (0.2470, 0.2435, 0.2616)

    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),      # 基本增強
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(cifar10_mean, cifar10_std),
    ])
    test_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(cifar10_mean, cifar10_std),
    ])

    trainset = torchvision.datasets.CIFAR10(root="./data", train=True,  download=True, transform=train_tf)
    testset  = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=test_tf)

    # CPU 也能跑：batch_size 可以略小一點；num_workers=0 在某些環境較穩
    use_cuda_like = (device.type == "cuda")
    batch_size = 128 if use_cuda_like else 64
    num_workers = 2 if use_cuda_like else 0
    pin_memory = use_cuda_like

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True,
                                              num_workers=num_workers, pin_memory=pin_memory)
    testloader  = torch.utils.data.DataLoader(testset,  batch_size=batch_size, shuffle=False,
                                              num_workers=num_workers, pin_memory=pin_memory)

    # ----- Model / Loss / Optim / LR -----
    model = CIFAR_CNN().to(device)
    print(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
    num_epochs = 20  # 只有 CPU 可先用 20；Colab/GPU 建議 50
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.1, epochs=num_epochs, steps_per_epoch=len(trainloader)
    )

    # ----- Train Loop -----
    train_losses, train_accs, val_losses, val_accs = [], [], [], []

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        # Train
        model.train()
        loss_meter = AvgMeter()
        correct = total = 0
        for imgs, labels in trainloader:
            imgs = imgs.to(device, non_blocking=use_cuda_like)
            labels = labels.to(device, non_blocking=use_cuda_like)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()

            loss_meter.update(loss.item(), imgs.size(0))
            _, preds = outputs.max(1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

        train_losses.append(loss_meter.avg)
        train_accs.append(correct / total)

        # Eval
        model.eval()
        val_loss_meter = AvgMeter()
        v_correct = v_total = 0
        with torch.no_grad():
            for imgs, labels in testloader:
                imgs = imgs.to(device, non_blocking=use_cuda_like)
                labels = labels.to(device, non_blocking=use_cuda_like)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss_meter.update(loss.item(), imgs.size(0))
                _, preds = outputs.max(1)
                v_total += labels.size(0)
                v_correct += (preds == labels).sum().item()

        val_losses.append(val_loss_meter.avg)
        val_accs.append(v_correct / v_total)

        print(f"Epoch {epoch:02d}/{num_epochs} | "
              f"Train Loss {train_losses[-1]:.4f} Acc {train_accs[-1]:.4f} | "
              f"Val Loss {val_losses[-1]:.4f} Acc {val_accs[-1]:.4f} | "
              f"Time {time.time()-t0:.1f}s")

    # Final test accuracy
    print(f"\n最佳驗證正確率：{max(val_accs):.4f}")

    # ----- Plots -----
    epochs = range(1, num_epochs + 1)
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss Curve"); plt.legend()
    plt.subplot(1,2,2)
    plt.plot(epochs, train_accs, label="Train Acc")
    plt.plot(epochs, val_accs, label="Validation Acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Accuracy Curve"); plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
