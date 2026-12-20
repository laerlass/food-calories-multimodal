import os
import re
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoModel, AutoTokenizer
import timm

from scripts.dataset import create_dataloaders


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_unfreeze_by_regex(module, pattern):
    for param in module.parameters():
        param.requires_grad = False
    if not pattern:
        return
    regex = re.compile(pattern)
    for name, param in module.named_parameters():
        if regex.search(name):
            param.requires_grad = True


class MultimodalCaloriesModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.image_encoder = timm.create_model(
            cfg.IMAGE_MODEL_NAME,
            pretrained=True,
            num_classes=0,
        )
        self.text_encoder = AutoModel.from_pretrained(cfg.TEXT_MODEL_NAME)

        img_dim = self.image_encoder.num_features
        txt_dim = self.text_encoder.config.hidden_size

        self.image_projection = nn.Sequential(
            nn.Linear(img_dim, cfg.HIDDEN_DIM),
            nn.LayerNorm(cfg.HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(cfg.DROPOUT),
        )
        self.text_projection = nn.Sequential(
            nn.Linear(txt_dim, cfg.HIDDEN_DIM),
            nn.LayerNorm(cfg.HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(cfg.DROPOUT),
        )
        self.mass_projection = nn.Sequential(
            nn.Linear(1, 32),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(cfg.HIDDEN_DIM * 2 + 32, cfg.HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(cfg.DROPOUT),
        )
        self.head = nn.Linear(cfg.HIDDEN_DIM, 1)

        set_unfreeze_by_regex(self.image_encoder, cfg.IMAGE_MODEL_UNFREEZE)
        set_unfreeze_by_regex(self.text_encoder, cfg.TEXT_MODEL_UNFREEZE)

    def forward(self, images, input_ids, attention_mask, mass=None):
        img_feat = self.image_encoder(images)
        txt_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        txt_feat = txt_out.last_hidden_state[:, 0, :]

        img_emb = self.image_projection(img_feat)
        txt_emb = self.text_projection(txt_feat)

        if mass is None:
            mass_feat = torch.zeros((images.size(0), 1), device=images.device, dtype=images.dtype)
        else:
            mass_feat = mass.unsqueeze(-1)
        mass_emb = self.mass_projection(mass_feat)

        fused = torch.cat([img_emb, txt_emb, mass_emb], dim=-1)
        hidden = self.classifier(fused)
        return self.head(hidden).squeeze(-1)


@torch.no_grad()
def evaluate_mae(model, loader, device):
    model.eval()
    criterion = nn.L1Loss(reduction="sum")
    total_abs_err = 0.0
    total_samples = 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        mass = batch["mass"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)

        preds = model(images, input_ids, attention_mask, mass)
        total_abs_err += criterion(preds, targets).item()
        total_samples += targets.size(0)
    return total_abs_err / max(total_samples, 1)


def train(cfg, device):
    seed_everything(cfg.SEED)
    tokenizer = AutoTokenizer.from_pretrained(cfg.TEXT_MODEL_NAME)
    train_loader, val_loader = create_dataloaders(cfg.train_df, cfg.val_df, cfg, tokenizer)

    model = MultimodalCaloriesModel(cfg).to(device)
    criterion = nn.L1Loss()

    optimizer = AdamW([
        {"params": model.text_encoder.parameters(), "lr": cfg.TEXT_LR},
        {"params": model.image_encoder.parameters(), "lr": cfg.IMAGE_LR},
        {"params": model.text_projection.parameters(), "lr": cfg.CLASSIFIER_LR},
        {"params": model.image_projection.parameters(), "lr": cfg.CLASSIFIER_LR},
        {"params": model.mass_projection.parameters(), "lr": cfg.CLASSIFIER_LR},
        {"params": model.classifier.parameters(), "lr": cfg.CLASSIFIER_LR},
        {"params": model.head.parameters(), "lr": cfg.CLASSIFIER_LR},
    ], weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=1e-6)

    best_val_mae = float("inf")
    history = {"train_mae": [], "val_mae": []}
    os.makedirs(os.path.dirname(cfg.SAVE_PATH) or ".", exist_ok=True)

    for epoch in range(1, cfg.EPOCHS + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            mass = batch["mass"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)

            optimizer.zero_grad()
            preds = model(images, input_ids, attention_mask, mass)
            loss = criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += loss.item() * targets.size(0)
            total_samples += targets.size(0)

        scheduler.step()
        train_mae = running_loss / max(total_samples, 1)
        val_mae = evaluate_mae(model, val_loader, device)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)

        print(f"Epoch {epoch}/{cfg.EPOCHS} | Train MAE: {train_mae:.2f} | Val MAE: {val_mae:.2f}", flush=True)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), cfg.SAVE_PATH)

    return model, history
