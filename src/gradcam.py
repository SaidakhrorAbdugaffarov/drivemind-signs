import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models
import torch.nn as nn

from utils import get_device, get_datasets, make_loaders

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x, class_idx):
        self.model.zero_grad()
        logits = self.model(x)
        score = logits[:, class_idx].sum()
        score.backward(retain_graph=True)

        grads = self.gradients  # [B, C, H, W]
        acts = self.activations # [B, C, H, W]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam

def unnormalize(img):
    # img: [3,H,W] torch
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std  = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    x = img.cpu() * std + mean
    return torch.clamp(x, 0, 1)

@torch.no_grad()
def get_batch(loader):
    for x, y in loader:
        return x, y

def main(data_dir="data", out_dir="outputs", n=6):
    device = get_device()
    train_ds, test_ds, class_names, dataset_name = get_datasets(data_dir)
    _, _, test_loader = make_loaders(train_ds, test_ds, batch_size=16)

    ckpt = torch.load(os.path.join(out_dir, "best_model.pt"), map_location=device)

    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_features, len(ckpt["class_names"])))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    # target layer: последний conv-блок
    target_layer = model.layer4[-1].conv2
    cam = GradCAM(model, target_layer)

    x, y = get_batch(test_loader)
    x = x.to(device)
    logits = model(x)
    preds = logits.argmax(dim=1)

    plt.figure(figsize=(12, 8))
    for i in range(min(n, x.size(0))):
        heat = cam(x[i:i+1], int(preds[i]))[0, 0].cpu().numpy()
        img = unnormalize(x[i]).permute(1, 2, 0).numpy()

        # наложение heatmap
        heat = (heat * 255).astype(np.uint8)
        plt.subplot(2, 3, i+1)
        plt.imshow(img)
        plt.imshow(heat, alpha=0.35)
        plt.axis("off")
        plt.title(f"true={int(y[i])}, pred={int(preds[i])}")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "gradcam_examples.png"))
    plt.close()
    print("Saved outputs/gradcam_examples.png")

if __name__ == "__main__":
    main()
