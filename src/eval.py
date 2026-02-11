import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm

from utils import get_device, get_datasets, make_loaders

@torch.no_grad()
def collect_preds(model, loader, device):
    model.eval()
    all_y, all_p = [], []
    for x, y in tqdm(loader, desc="Evaluating"):
        x = x.to(device)
        logits = model(x)
        p = logits.argmax(dim=1).cpu().numpy()
        all_p.append(p)
        all_y.append(y.numpy())
    return np.concatenate(all_y), np.concatenate(all_p)

def main(data_dir="data", out_dir="outputs"):
    device = get_device()
    train_ds, test_ds, class_names, dataset_name = get_datasets(data_dir)
    _, _, test_loader = make_loaders(train_ds, test_ds, batch_size=128)

    ckpt = torch.load(os.path.join(out_dir, "best_model.pt"), map_location=device)

    # Восстановим модель так же, как в train.py (resnet18 + linear)
    from torchvision import models
    import torch.nn as nn
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_features, len(ckpt["class_names"])))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    y_true, y_pred = collect_preds(model, test_loader, device)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 10))
    disp = ConfusionMatrixDisplay(cm)
    disp.plot(values_format="d", colorbar=False)
    plt.title(f"Confusion Matrix ({ckpt['dataset_name']})")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()

    print("Saved outputs/confusion_matrix.png")

if __name__ == "__main__":
    main()
