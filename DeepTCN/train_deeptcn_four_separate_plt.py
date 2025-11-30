import os
import math
import random
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt


# ==============================
# CONFIG
# ==============================
NPZ_PATH = r"F:\thesis\dataset\WhoIsAlyx\who-is-alyx\wia_xr_gender_age_height_weight_seq_200_with_pid_clean.npz"

BASE_DIR = os.path.dirname(NPZ_PATH)
CHECKPOINT_GENDER = os.path.join(BASE_DIR, "best_deeptcn_gender_only.pth")
CHECKPOINT_AGE    = os.path.join(BASE_DIR, "best_deeptcn_age_only.pth")
CHECKPOINT_HEIGHT = os.path.join(BASE_DIR, "best_deeptcn_height_only.pth")
CHECKPOINT_WEIGHT = os.path.join(BASE_DIR, "best_deeptcn_weight_only.pth")

BATCH_SIZE = 256
NUM_EPOCHS = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
VAL_SPLIT_RATIO = 0.1  # 10% of train sequences as validation
SEED = 42


# ==============================
# UTILS
# ==============================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


def get_device():
    # xpu first (Intel GPU), then CUDA, then CPU
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def compute_class_weights(labels: np.ndarray):
    """
    Compute inverse-frequency class weights for gender.
    """
    classes, counts = np.unique(labels, return_counts=True)
    total = counts.sum()
    weights = total / (len(classes) * counts.astype(np.float32))
    max_class = classes.max()
    weight_array = np.ones(max_class + 1, dtype=np.float32)
    for c, w in zip(classes, weights):
        weight_array[c] = w
    return weight_array


# ==============================
# DATASET
# ==============================
class Alyx4TargetDataset(Dataset):
    def __init__(self, X, y_gender, y_age, y_height, y_weight):
        self.X = X.astype(np.float32)
        self.y_gender = y_gender.astype(np.int64)
        self.y_age = y_age.astype(np.float32)
        self.y_height = y_height.astype(np.float32)
        self.y_weight = y_weight.astype(np.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx])               # (T, C)
        gender = torch.tensor(self.y_gender[idx])       # long
        age = torch.tensor(self.y_age[idx])             # float
        height = torch.tensor(self.y_height[idx])       # float
        weight = torch.tensor(self.y_weight[idx])       # float
        return {
            "X": x,
            "gender": gender,
            "age": age,
            "height": height,
            "weight": weight,
        }


# ==============================
# DEEPTCN BACKBONE + HEAD
# ==============================
class TemporalBlock(nn.Module):
    """
    Basic residual TCN block with two Conv1d layers.
    Non-causal, uses padding to keep sequence length.
    """

    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

        if in_channels != out_channels:
            self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.downsample = None

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout(out)

        if self.downsample is not None:
            residual = self.downsample(residual)

        out = out + residual
        out = self.relu(out)
        return out


class DeepTCNEmbeddingNet(nn.Module):
    """
    Deep TCN backbone that outputs a fixed-size embedding.
    - Several TemporalBlocks with dilations 1,2,4,8,16,32.
    - Global average pooling over time.
    - Linear layer to 128-D embedding.
    """

    def __init__(self, in_channels, num_levels=6, base_channels=64,
                 kernel_size=3, dropout=0.3, embedding_dim=128):
        super().__init__()

        layers = []
        channels = in_channels
        for i in range(num_levels):
            dilation = 2 ** i
            out_ch = base_channels
            layers.append(
                TemporalBlock(
                    in_channels=channels,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
            channels = out_ch

        self.network = nn.Sequential(*layers)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc_embed = nn.Linear(channels, embedding_dim)

    def forward(self, x):
        """
        x: (B, C, T)
        """
        x = self.network(x)           # (B, C_out, T)
        x = self.global_avg_pool(x)   # (B, C_out, 1)
        x = x.squeeze(-1)             # (B, C_out)
        emb = self.fc_embed(x)        # (B, 128)
        return emb


class DeepTCNHeadModel(nn.Module):
    """
    Generic DeepTCN model:
    - DeepTCNEmbeddingNet backbone
    - MLP head to out_dim
    out_dim=2  -> gender (classification)
    out_dim=1  -> age / height / weight (regression)
    """

    def __init__(self, in_channels, out_dim):
        super().__init__()
        embedding_dim = 128
        self.backbone = DeepTCNEmbeddingNet(
            in_channels=in_channels,
            num_levels=6,
            base_channels=64,
            kernel_size=3,
            dropout=0.3,
            embedding_dim=embedding_dim,
        )
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(64, out_dim),
        )

    def forward(self, x):
        """
        x: (B, T, C)
        """
        x = x.permute(0, 2, 1)   # (B, C, T)
        emb = self.backbone(x)   # (B, 128)
        out = self.head(emb)     # (B, out_dim)
        return out


# ==============================
# TRAIN / EVAL HELPERS
# ==============================
def train_classifier_one_epoch(model, loader, optimizer, device, criterion):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        X = batch["X"].to(device)
        y = batch["gender"].to(device)

        optimizer.zero_grad()
        logits = model(X)              # (B, 2)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * X.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += X.size(0)

    avg_loss = running_loss / total
    acc = correct / total
    return avg_loss, acc


def eval_classifier(model, loader, device, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            X = batch["X"].to(device)
            y = batch["gender"].to(device)

            logits = model(X)
            loss = criterion(logits, y)

            running_loss += loss.item() * X.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += X.size(0)

    avg_loss = running_loss / total
    acc = correct / total
    return avg_loss, acc


def train_regressor_one_epoch(label_name, model, loader, optimizer, device, criterion):
    model.train()
    running_loss = 0.0
    total = 0

    for batch in loader:
        X = batch["X"].to(device)
        y = batch[label_name].to(device).float()

        optimizer.zero_grad()
        preds = model(X).squeeze(-1)   # (B,)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * X.size(0)
        total += X.size(0)

    avg_loss = running_loss / total
    return avg_loss


def eval_regressor(label_name, model, loader, device, criterion):
    model.eval()
    running_loss = 0.0
    abs_error = 0.0
    sq_error = 0.0
    total = 0

    with torch.no_grad():
        for batch in loader:
            X = batch["X"].to(device)
            y = batch[label_name].to(device).float()

            preds = model(X).squeeze(-1)
            loss = criterion(preds, y)

            running_loss += loss.item() * X.size(0)
            abs_error += (preds - y).abs().sum().item()
            sq_error += ((preds - y) ** 2).sum().item()
            total += X.size(0)

    avg_loss = running_loss / total
    mae = abs_error / total
    rmse = math.sqrt(sq_error / total)
    return avg_loss, mae, rmse


# ==============================
# PLOTTING HELPERS (ACC / MAE)
# ==============================
def plot_gender_history(history, save_dir):
    """
    Plot train vs test accuracy (%) over epochs.
    history: dict with 'train_acc', 'test_acc'
    """
    if not history["train_acc"]:
        return

    epochs = range(1, len(history["train_acc"]) + 1)

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Acc (%)")
    plt.plot(epochs, [a * 100 for a in history["test_acc"]], label="Test Acc (%)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("DeepTCN Gender - Train vs Test Accuracy")
    plt.legend()
    plt.grid(True)

    out_path = os.path.join(save_dir, "deeptcn_gender_train_test_acc.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print("Saved gender train/test accuracy curve to:", out_path)


def plot_regression_history(history, label_name, save_dir):
    """
    Plot train vs test MAE over epochs for regression.
    history: dict with 'train_mae', 'test_mae'
    """
    if not history["train_mae"]:
        return

    epochs = range(1, len(history["train_mae"]) + 1)

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history["train_mae"], label="Train MAE")
    plt.plot(epochs, history["test_mae"], label="Test MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.title(f"DeepTCN {label_name.capitalize()} - Train vs Test MAE")
    plt.legend()
    plt.grid(True)

    out_path = os.path.join(save_dir, f"deeptcn_{label_name}_train_test_mae.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {label_name} train/test MAE curve to:", out_path)


# ==============================
# MAIN
# ==============================
def main():
    set_seed(SEED)
    device = get_device()
    print("Using device:", device)

    # ---- Load NPZ ----
    print("Loading NPZ from:", NPZ_PATH)
    data = np.load(NPZ_PATH, allow_pickle=True)
    print("NPZ keys:", list(data.keys()))

    X = data["X"]                     # (N, T, C)
    y_gender = data["y_gender"]
    y_age = data["y_age"]
    y_height = data["y_height"]
    y_weight = data["y_weight"]
    player_ids = data["player_ids"]

    print("X shape:", X.shape)
    print("y_gender shape:", y_gender.shape)
    print("y_age shape:", y_age.shape)
    print("y_height shape:", y_height.shape)
    print("y_weight shape:", y_weight.shape)
    print("player_ids shape:", player_ids.shape)

    N, T, C = X.shape
    print("Num features:", C)

    # ---- Normalize using stored means/stds if available ----
    if "means" in data and "stds" in data:
        means = data["means"]
        stds = data["stds"]
        print("Using stored means/stds for normalization.")
        stds_safe = np.where(stds == 0, 1.0, stds)
        X = (X - means[None, None, :]) / stds_safe[None, None, :]
    else:
        print("No means/stds found, computing from X.")
        means = X.mean(axis=(0, 1), keepdims=False)
        stds = X.std(axis=(0, 1), keepdims=False)
        stds_safe = np.where(stds == 0, 1.0, stds)
        X = (X - means[None, None, :]) / stds_safe[None, None, :]

    # ---- Player-wise train/test split (80/20) ----
    unique_players = np.unique(player_ids)
    print("Total players:", len(unique_players))

    rng = np.random.default_rng(SEED)
    rng.shuffle(unique_players)

    num_train_players = int(len(unique_players) * 0.8)
    train_players = unique_players[:num_train_players]
    test_players = unique_players[num_train_players:]

    print("Train players:", len(train_players))
    print("Test players:", len(test_players))

    train_mask = np.isin(player_ids, train_players)
    test_mask = np.isin(player_ids, test_players)

    X_train_full = X[train_mask]
    y_gender_train_full = y_gender[train_mask]
    y_age_train_full = y_age[train_mask]
    y_height_train_full = y_height[train_mask]
    y_weight_train_full = y_weight[train_mask]

    X_test = X[test_mask]
    y_gender_test = y_gender[test_mask]
    y_age_test = y_age[test_mask]
    y_height_test = y_height[test_mask]
    y_weight_test = y_weight[test_mask]

    print("Train sequences (before val split):", X_train_full.shape[0])
    print("Test sequences:", X_test.shape[0])

    # ---- Sequence-level validation split from train ----
    num_train_full = X_train_full.shape[0]
    indices = np.arange(num_train_full)
    rng.shuffle(indices)

    num_val = int(VAL_SPLIT_RATIO * num_train_full)
    val_indices = indices[:num_val]
    train_indices = indices[num_val:]

    X_train = X_train_full[train_indices]
    y_gender_train = y_gender_train_full[train_indices]
    y_age_train = y_age_train_full[train_indices]
    y_height_train = y_height_train_full[train_indices]
    y_weight_train = y_weight_train_full[train_indices]

    X_val = X_train_full[val_indices]
    y_gender_val = y_gender_train_full[val_indices]
    y_age_val = y_age_train_full[val_indices]
    y_height_val = y_height_train_full[val_indices]
    y_weight_val = y_weight_train_full[val_indices]

    print("Final train sequences:", X_train.shape[0])
    print("Val sequences:", X_val.shape[0])

    # ---- Datasets & Loaders (shared across tasks) ----
    train_dataset = Alyx4TargetDataset(
        X_train, y_gender_train, y_age_train, y_height_train, y_weight_train
    )
    val_dataset = Alyx4TargetDataset(
        X_val, y_gender_val, y_age_val, y_height_val, y_weight_val
    )
    test_dataset = Alyx4TargetDataset(
        X_test, y_gender_test, y_age_test, y_height_test, y_weight_test
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,      # IMPORTANT for Windows + xpu
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    print("train_loader num_workers:", train_loader.num_workers)
    print("val_loader num_workers:", val_loader.num_workers)
    print("test_loader num_workers:", test_loader.num_workers)

    # =====================================================
    # 1. GENDER MODEL (classification, separate DeepTCN model)
    # =====================================================
    print("\n=== Training GENDER-only DeepTCN model ===")
    gender_model = DeepTCNHeadModel(in_channels=C, out_dim=2).to(device)
    gender_class_weights_np = compute_class_weights(y_gender_train)
    gender_class_weights = torch.tensor(
        gender_class_weights_np, dtype=torch.float32, device=device
    )
    print("Gender class weights:", gender_class_weights_np)

    crit_gender = nn.CrossEntropyLoss(weight=gender_class_weights)
    optim_gender = torch.optim.Adam(
        gender_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    best_val_acc = 0.0
    best_epoch = -1

    gender_history = {
        "train_acc": [],
        "test_acc": [],
    }

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_classifier_one_epoch(
            gender_model, train_loader, optim_gender, device, crit_gender
        )
        val_loss, val_acc = eval_classifier(
            gender_model, val_loader, device, crit_gender
        )
        # test accuracy for curve
        test_loss_epoch, test_acc_epoch = eval_classifier(
            gender_model, test_loader, device, crit_gender
        )

        gender_history["train_acc"].append(train_acc)
        gender_history["test_acc"].append(test_acc_epoch)

        print(
            f"[GENDER] Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} acc={val_acc*100:.2f}% | "
            f"test_acc={test_acc_epoch*100:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": gender_model.state_dict(),
                    "optimizer_state_dict": optim_gender.state_dict(),
                    "val_acc": val_acc,
                },
                CHECKPOINT_GENDER,
            )
            print(f"  -> Saved best gender model to {CHECKPOINT_GENDER}")

    print(f"Best gender val acc: {best_val_acc*100:.2f}% at epoch {best_epoch}")

    # Load best and test
    if os.path.exists(CHECKPOINT_GENDER):
        ckpt = torch.load(CHECKPOINT_GENDER, map_location=device)
        gender_model.load_state_dict(ckpt["model_state_dict"])

    test_loss, test_acc = eval_classifier(
        gender_model, test_loader, device, crit_gender
    )
    print("\n[GENDER] TEST (best ckpt): loss={:.4f}, acc={:.2f}%".format(
        test_loss, test_acc*100
    ))

    # Plot gender train vs test accuracy
    plot_gender_history(gender_history, BASE_DIR)

    # =====================================================
    # 2. AGE MODEL (regression, separate DeepTCN model)
    # =====================================================
    print("\n=== Training AGE-only DeepTCN model ===")
    age_model = DeepTCNHeadModel(in_channels=C, out_dim=1).to(device)
    crit_age = nn.MSELoss()
    optim_age = torch.optim.Adam(
        age_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    best_val_mae = float("inf")
    best_epoch = -1

    age_history = {
        "train_mae": [],
        "test_mae": [],
    }

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_regressor_one_epoch(
            "age", age_model, train_loader, optim_age, device, crit_age
        )

        # val metrics (for best ckpt)
        val_loss, val_mae, val_rmse = eval_regressor(
            "age", age_model, val_loader, device, crit_age
        )
        # train & test MAE for curves
        _, train_mae, _ = eval_regressor(
            "age", age_model, train_loader, device, crit_age
        )
        _, test_mae_epoch, _ = eval_regressor(
            "age", age_model, test_loader, device, crit_age
        )

        age_history["train_mae"].append(train_mae)
        age_history["test_mae"].append(test_mae_epoch)

        print(
            f"[AGE] Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} MAE={val_mae:.3f} RMSE={val_rmse:.3f} | "
            f"train_MAE={train_mae:.3f} | test_MAE={test_mae_epoch:.3f}"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": age_model.state_dict(),
                    "optimizer_state_dict": optim_age.state_dict(),
                    "val_mae": val_mae,
                },
                CHECKPOINT_AGE,
            )
            print(f"  -> Saved best age model to {CHECKPOINT_AGE}")

    print(f"Best age val MAE: {best_val_mae:.3f} at epoch {best_epoch}")

    if os.path.exists(CHECKPOINT_AGE):
        ckpt = torch.load(CHECKPOINT_AGE, map_location=device)
        age_model.load_state_dict(ckpt["model_state_dict"])

    test_loss, test_mae, test_rmse = eval_regressor(
        "age", age_model, test_loader, device, crit_age
    )
    print(
        "\n[AGE] TEST (best ckpt): loss={:.4f}, MAE={:.3f}, RMSE={:.3f}".format(
            test_loss, test_mae, test_rmse
        )
    )

    plot_regression_history(age_history, "age", BASE_DIR)

    # =====================================================
    # 3. HEIGHT MODEL (regression, separate DeepTCN model)
    # =====================================================
    print("\n=== Training HEIGHT-only DeepTCN model ===")
    height_model = DeepTCNHeadModel(in_channels=C, out_dim=1).to(device)
    crit_height = nn.MSELoss()
    optim_height = torch.optim.Adam(
        height_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    best_val_mae = float("inf")
    best_epoch = -1

    height_history = {
        "train_mae": [],
        "test_mae": [],
    }

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_regressor_one_epoch(
            "height", height_model, train_loader, optim_height, device, crit_height
        )

        val_loss, val_mae, val_rmse = eval_regressor(
            "height", height_model, val_loader, device, crit_height
        )
        _, train_mae, _ = eval_regressor(
            "height", height_model, train_loader, device, crit_height
        )
        _, test_mae_epoch, _ = eval_regressor(
            "height", height_model, test_loader, device, crit_height
        )

        height_history["train_mae"].append(train_mae)
        height_history["test_mae"].append(test_mae_epoch)

        print(
            f"[HEIGHT] Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} MAE={val_mae:.3f} RMSE={val_rmse:.3f} | "
            f"train_MAE={train_mae:.3f} | test_MAE={test_mae_epoch:.3f}"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": height_model.state_dict(),
                    "optimizer_state_dict": optim_height.state_dict(),
                    "val_mae": val_mae,
                },
                CHECKPOINT_HEIGHT,
            )
            print(f"  -> Saved best height model to {CHECKPOINT_HEIGHT}")

    print(f"Best height val MAE: {best_val_mae:.3f} at epoch {best_epoch}")

    if os.path.exists(CHECKPOINT_HEIGHT):
        ckpt = torch.load(CHECKPOINT_HEIGHT, map_location=device)
        height_model.load_state_dict(ckpt["model_state_dict"])

    test_loss, test_mae, test_rmse = eval_regressor(
        "height", height_model, test_loader, device, crit_height
    )
    print(
        "\n[HEIGHT] TEST (best ckpt): loss={:.4f}, MAE={:.3f}, RMSE={:.3f}".format(
            test_loss, test_mae, test_rmse
        )
    )

    plot_regression_history(height_history, "height", BASE_DIR)

    # =====================================================
    # 4. WEIGHT MODEL (regression, separate DeepTCN model)
    # =====================================================
    print("\n=== Training WEIGHT-only DeepTCN model ===")
    weight_model = DeepTCNHeadModel(in_channels=C, out_dim=1).to(device)
    crit_weight = nn.MSELoss()
    optim_weight = torch.optim.Adam(
        weight_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    best_val_mae = float("inf")
    best_epoch = -1

    weight_history = {
        "train_mae": [],
        "test_mae": [],
    }

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_regressor_one_epoch(
            "weight", weight_model, train_loader, optim_weight, device, crit_weight
        )

        val_loss, val_mae, val_rmse = eval_regressor(
            "weight", weight_model, val_loader, device, crit_weight
        )
        _, train_mae, _ = eval_regressor(
            "weight", weight_model, train_loader, device, crit_weight
        )
        _, test_mae_epoch, _ = eval_regressor(
            "weight", weight_model, test_loader, device, crit_weight
        )

        weight_history["train_mae"].append(train_mae)
        weight_history["test_mae"].append(test_mae_epoch)

        print(
            f"[WEIGHT] Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} MAE={val_mae:.3f} RMSE={val_rmse:.3f} | "
            f"train_MAE={train_mae:.3f} | test_MAE={test_mae_epoch:.3f}"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": weight_model.state_dict(),
                    "optimizer_state_dict": optim_weight.state_dict(),
                    "val_mae": val_mae,
                },
                CHECKPOINT_WEIGHT,
            )
            print(f"  -> Saved best weight model to {CHECKPOINT_WEIGHT}")

    print(f"Best weight val MAE: {best_val_mae:.3f} at epoch {best_epoch}")

    if os.path.exists(CHECKPOINT_WEIGHT):
        ckpt = torch.load(CHECKPOINT_WEIGHT, map_location=device)
        weight_model.load_state_dict(ckpt["model_state_dict"])

    test_loss, test_mae, test_rmse = eval_regressor(
        "weight", weight_model, test_loader, device, crit_weight
    )
    print(
        "\n[WEIGHT] TEST (best ckpt): loss={:.4f}, MAE={:.3f}, RMSE={:.3f}".format(
            test_loss, test_mae, test_rmse
        )
    )

    plot_regression_history(weight_history, "weight", BASE_DIR)


if __name__ == "__main__":
    main()
