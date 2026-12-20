import os
import html
import re
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")


def load_ingredients_map(ingredients_csv_path):
    ing_df = pd.read_csv(ingredients_csv_path)
    id_col = "id" if "id" in ing_df.columns else ing_df.columns[0]
    name_col = "ingr" if "ingr" in ing_df.columns else ing_df.columns[1]
    return dict(zip(ing_df[id_col].astype(str), ing_df[name_col].astype(str)))


def decode_ingredients(raw_ingredients, ing_map):
    if pd.isna(raw_ingredients):
        return ""
    tokens = [t.strip() for t in str(raw_ingredients).split(";") if t.strip()]
    names = []
    for token in tokens:
        code = token.replace("ingr_", "").lstrip("0") or "0"
        name = ing_map.get(token) or ing_map.get(code) or token
        names.append(name)
    text = html.unescape(", ".join(names))
    text = TAG_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip().lower()


def prepare_dish_dataframe(dish_csv_path, ingredients_csv_path, drop_deprecated=False):
    df = pd.read_csv(dish_csv_path)
    ing_map = load_ingredients_map(ingredients_csv_path)
    df["ingredients_text"] = df["ingredients"].apply(lambda x: decode_ingredients(x, ing_map))
    if drop_deprecated and "ingredients_text" in df.columns:
        df = df[~df["ingredients_text"].str.contains("deprecated", case=False, na=False)].reset_index(drop=True)
    return df


def get_image_transforms(img_size=224, is_train=True):
    if is_train:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


class FoodCaloriesDataset(Dataset):
    def __init__(self, df, data_dir, tokenizer, max_len=128, transform=None, mass_mean=0.0, mass_std=1.0, is_test=False):
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.transform = transform
        self.mass_mean = float(mass_mean)
        self.mass_std = float(mass_std) if float(mass_std) > 0 else 1.0
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        dish_id = str(row["dish_id"])
        img_path = os.path.join(self.data_dir, "images", dish_id, "rgb.png")
        if os.path.exists(img_path):
            image = Image.open(img_path).convert("RGB")
        else:
            image = Image.new("RGB", (224, 224), (0, 0, 0))
        if self.transform is not None:
            image = self.transform(image)

        text = str(row.get("ingredients_text", ""))
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )

        mass_raw = float(row["total_mass"]) if "total_mass" in row and pd.notna(row["total_mass"]) else self.mass_mean
        mass_norm = (mass_raw - self.mass_mean) / self.mass_std

        item = {
            "dish_id": dish_id,
            "image": image,
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "mass": torch.tensor(mass_norm, dtype=torch.float32),
        }
        if not self.is_test and "total_calories" in row:
            item["target"] = torch.tensor(float(row["total_calories"]), dtype=torch.float32)
        return item


def create_dataloaders(train_df, val_df, cfg, tokenizer):
    mass_mean = float(train_df["total_mass"].mean())
    mass_std = float(train_df["total_mass"].std()) or 1.0
    cfg.MASS_MEAN = mass_mean
    cfg.MASS_STD = mass_std

    train_ds = FoodCaloriesDataset(
        train_df,
        data_dir=cfg.DATA_DIR,
        tokenizer=tokenizer,
        max_len=cfg.MAX_LEN,
        transform=get_image_transforms(cfg.IMG_SIZE, is_train=True),
        mass_mean=mass_mean,
        mass_std=mass_std,
        is_test=False,
    )
    val_ds = FoodCaloriesDataset(
        val_df,
        data_dir=cfg.DATA_DIR,
        tokenizer=tokenizer,
        max_len=cfg.MAX_LEN,
        transform=get_image_transforms(cfg.IMG_SIZE, is_train=False),
        mass_mean=mass_mean,
        mass_std=mass_std,
        is_test=False,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
    )
    return train_loader, val_loader
