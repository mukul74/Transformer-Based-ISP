# ============================================================
# RAW -> RGB Fine-tuning with ViT + Mixture of Experts (MoE)
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import timm
import rawpy
import numpy as np
import cv2
import glob
from PIL import Image
import matplotlib.pyplot as plt
import os

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ============================================================
# Dataset
# ============================================================

class DNGToRGBDataset(Dataset):
    def __init__(self, raw_dir, rgb_dir, image_size=128):
        self.raw_dir = raw_dir
        self.rgb_dir = rgb_dir
        self.image_size = image_size
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor()
        ])

        raw_files = glob.glob(os.path.join(raw_dir, "*.dng"))
        rgb_files = glob.glob(os.path.join(rgb_dir, "*.png")) + glob.glob(os.path.join(rgb_dir, "*.jpg"))

        raw_stems = {os.path.splitext(os.path.basename(f))[0]: f for f in raw_files}
        rgb_stems = {os.path.splitext(os.path.basename(f))[0]: f for f in rgb_files}

        common_stems = sorted(list(set(raw_stems.keys()) & set(rgb_stems.keys())))
        if not common_stems:
            raise ValueError(f"No matching RAW↔RGB pairs found between {raw_dir} and {rgb_dir}")

        self.pairs = [(raw_stems[s], rgb_stems[s]) for s in common_stems]
        print(f"Found {len(self.pairs)} matched RAW↔RGB pairs.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        raw_path, rgb_path = self.pairs[idx]

        with rawpy.imread(raw_path) as raw:
            raw_img = raw.raw_image_visible.astype(np.float32)
        raw_img /= np.max(raw_img)
        raw_img = np.expand_dims(raw_img, axis=0)  # [1, H, W]
        raw_tensor = torch.tensor(raw_img, dtype=torch.float32)

        rgb_img = Image.open(rgb_path).convert("RGB")
        rgb_tensor = self.transform(rgb_img)

        return raw_tensor, rgb_tensor


# ============================================================
# Model: Pretrained ViT + MoE ISP Experts
# ============================================================

class ISPExpert(nn.Module):
    def __init__(self, in_ch=1, out_ch=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, out_ch, 3, padding=1)
        )

    def forward(self, x):
        return self.net(x)


class ViT_MoE_ISP(nn.Module):
    def __init__(self, num_experts=4, pretrained_vit=True, unfreeze_blocks=2):
        super().__init__()
        self.num_experts = num_experts

        self.vit = timm.create_model("vit_base_patch16_224", pretrained=pretrained_vit)
        self.vit.head = nn.Identity()

        for param in self.vit.parameters():
            param.requires_grad = False
        for block in self.vit.blocks[-unfreeze_blocks:]:
            for p in block.parameters():
                p.requires_grad = True

        vit_out_dim = self.vit.num_features
        self.controller = nn.Sequential(
            nn.Linear(vit_out_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_experts)
        )

        self.experts = nn.ModuleList([ISPExpert() for _ in range(num_experts)])

    def forward(self, x):
        b = x.shape[0]
        vit_in = F.interpolate(x, size=(224, 224), mode="bilinear")
        vit_in = vit_in.repeat(1, 3, 1, 1)

        vit_features = self.vit(vit_in)
        logits = self.controller(vit_features)
        gates = F.softmax(logits, dim=-1)

        expert_outs = torch.stack([exp(x) for exp in self.experts], dim=1)
        rgb_out = torch.sum(expert_outs * gates.view(b, self.num_experts, 1, 1, 1), dim=1)
        return {"rgb": rgb_out, "logits": logits, "gates": gates}

    def get_param_groups(self, base_lr, vit_lr):
        return [
            {"params": self.vit.parameters(), "lr": vit_lr},
            {"params": list(self.controller.parameters()) + list(self.experts.parameters()), "lr": base_lr},
        ]


# ============================================================
# MoE Regularization
# ============================================================

def moe_regularization(logits, gates, lambda_ent=0.01, lambda_bal=0.01):
    ent = - (gates * torch.log(gates + 1e-8)).sum(dim=1).mean()
    expert_mean = gates.mean(dim=0)
    balance = expert_mean.var()
    reg_loss = -lambda_ent * ent + lambda_bal * balance
    return reg_loss, ent.item(), balance.item()


# ============================================================
# Training Loop
# ============================================================

def train_one_epoch_amp(model, dataloader, optimizer, scaler, device,
                        criterion_rgb, lambda_ent=0.01, lambda_bal=0.01):
    model.train()
    total_loss = 0
    for i, (raw, rgb_gt) in enumerate(dataloader):
        raw, rgb_gt = raw.to(device), rgb_gt.to(device)
        optimizer.zero_grad(set_to_none=True)

        try:
            with autocast():
                out = model(raw)
                rgb_pred = out["rgb"]
                loss_rgb = criterion_rgb(rgb_pred, rgb_gt)
                reg_loss, _, _ = moe_regularization(out["logits"], out["gates"],
                                                    lambda_ent=lambda_ent, lambda_bal=lambda_bal)
                loss = loss_rgb + reg_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.empty_cache()

        except RuntimeError as e:
            if "out of memory" in str(e):
                print("⚠️ OOM, skipping batch")
                torch.cuda.empty_cache()
                continue
            else:
                raise e

        total_loss += loss.item()
        if i % 20 == 0:
            print(f"Batch {i}/{len(dataloader)} | Loss: {loss.item():.4f}")

    return total_loss / max(1, len(dataloader))


def run_training(model, train_loader, val_loader, device, num_epochs=5, lr=1e-4):
    criterion_rgb = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.get_param_groups(base_lr=lr, vit_lr=1e-5), weight_decay=1e-6)
    scaler = GradScaler(enabled=(device == "cuda"))

    best_loss = float("inf")
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        train_loss = train_one_epoch_amp(model, train_loader, optimizer, scaler, device, criterion_rgb)

        model.eval()
        val_loss = 0
        with torch.no_grad(), autocast(device_type=device):
            for raw, rgb_gt in val_loader:
                raw, rgb_gt = raw.to(device), rgb_gt.to(device)
                out = model(raw)
                val_loss += criterion_rgb(out["rgb"], rgb_gt).item()
        val_loss /= len(val_loader)

        print(f"Validation Loss: {val_loss:.4f}")
        torch.save(model.state_dict(), f"vit_moe_isp_epoch{epoch+1}.pth")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), "vit_moe_isp_best.pth")
            print("✓ Saved best model")

    print("Training complete.")


# ============================================================
# Visualization Utilities
# ============================================================

def plot_expert_usage(model, dataloader, device, num_experts):
    model.eval()
    all_gates = []
    with torch.no_grad():
        for raw, _ in dataloader:
            raw = raw.to(device)
            out = model(raw)
            gates = out["gates"].cpu()
            all_gates.append(gates)
    all_gates = torch.cat(all_gates, dim=0)
    mean_usage = all_gates.mean(dim=0).numpy()

    plt.figure(figsize=(8, 4))
    plt.bar(np.arange(num_experts), mean_usage, color="skyblue")
    plt.title("Average Expert Usage across Dataset")
    plt.xlabel("Expert Index")
    plt.ylabel("Mean Activation Probability")
    plt.show()


# ============================================================
# Run Training
# ============================================================

raw_dir = r"C:\Users\Admin\Downloads\archive\final\raw_images"
rgb_dir = r"C:\Users\Admin\Downloads\archive\final\rgb_images"
train_set = DNGToRGBDataset(raw_dir, rgb_dir, image_size=128)
val_set   = DNGToRGBDataset(raw_dir, rgb_dir, image_size=128)

train_loader = DataLoader(train_set, batch_size=1, shuffle=True)
val_loader   = DataLoader(val_set, batch_size=1)

model = ViT_MoE_ISP(pretrained_vit=True, unfreeze_blocks=2).to(device)
run_training(model, train_loader, val_loader, device, num_epochs=5, lr=1e-4)

plot_expert_usage(model, val_loader, device, num_experts=4)
