"""
train_new_models.py
Trains and evaluates:
  1. LSTM (PyTorch) -> saved_models/lstm_model.pth
  2. GRU (PyTorch) -> saved_models/gru_model.pth
  3. KNN (tuned Pipeline) -> saved_models/knn_model.pkl
  4. K-Means (unsupervised + majority-vote label mapping) -> saved_models/kmeans_model.pkl
  5. SVM (tuned RBF SVC with probability=True) -> saved_models/svm_model.pkl
  6. CNN (PyTorch StellarCNN on 10,000 real SDSS JPEG images) -> saved_models/cnn_model.pth
Saves all models into steller22/stellar-dashboard/saved_models/ and metrics to data/processed/new_models_metrics.json.
"""
import os
import json
import copy
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, Dataset
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.config import ROOT_DIR, STAR_DATA_PATH, SAVED_MODELS_DIR, PROCESSED_DATA_DIR

SDSS_IMG_DIR = os.path.join(ROOT_DIR, "data", "raw", "sdss_images")
FEATS = ["alpha", "delta", "ultraviolet", "green", "red", "infrared_1", "infrared_2", "redshift"]


class StellarLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, num_classes=3, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class StellarGRU(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, num_classes=3, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class StellarCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class SDSSImageDataset(Dataset):
    def __init__(self, samples, img_size=64):
        self.samples = samples
        self.img_size = img_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB").resize((self.img_size, self.img_size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)
        return tensor, label


def eval_metrics(y_true, y_pred):
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def load_tabular_split():
    df = pd.read_csv(STAR_DATA_PATH)
    drop_cols = ["obj_ID", "spec_obj_ID", "run_ID", "rerun_ID", "field_ID", "fiber_ID", "plate", "cam_col"]
    df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns])
    df_clean.rename(columns={"u": "ultraviolet", "g": "green", "r": "red", "i": "infrared_1", "z": "infrared_2"}, inplace=True)
    for col in ["ultraviolet", "green", "infrared_2"]:
        df_clean.loc[df_clean[col] == -9999, col] = np.nan
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    X = df_clean[FEATS].copy()
    y = df_clean["class"].copy()
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_rnn(model_cls, save_name, X_train, X_val, X_test, y_train, y_val, y_test, le, mlp_scaler, epochs=18):
    print(f"\n--- Training {save_name} ---")
    y_tr = le.transform(y_train)
    y_va = le.transform(y_val)
    y_te = le.transform(y_test)

    X_tr = torch.tensor(mlp_scaler.transform(X_train), dtype=torch.float32).unsqueeze(-1)
    X_va = torch.tensor(mlp_scaler.transform(X_val), dtype=torch.float32).unsqueeze(-1)
    X_te = torch.tensor(mlp_scaler.transform(X_test), dtype=torch.float32).unsqueeze(-1)

    tr_loader = DataLoader(TensorDataset(X_tr, torch.tensor(y_tr, dtype=torch.long)), batch_size=256, shuffle=True)
    model = model_cls(input_size=1, hidden_size=64, num_layers=2, num_classes=len(le.classes_), dropout=0.2)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)

    best_f1 = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            va_pred = model(X_va).argmax(1).numpy()
        f1 = f1_score(y_va, va_pred, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_state = copy.deepcopy(model.state_dict())
        if ep % 6 == 0 or ep == epochs:
            print(f"  Epoch {ep}/{epochs} | Val Macro F1: {f1:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_pred = model(X_te).argmax(1).numpy()
    metrics = eval_metrics(y_te, te_pred)
    print(f"  Test Metrics: {metrics}")

    torch.save({
        "state_dict": model.state_dict(),
        "input_size": 1, "hidden_size": 64, "num_layers": 2,
        "num_classes": len(le.classes_), "dropout": 0.2, "seq_len": 8,
        "class_names": list(le.classes_),
    }, os.path.join(SAVED_MODELS_DIR, save_name))
    return metrics


def train_knn(X_train, X_val, X_test, y_train, y_val, y_test):
    print("\n--- Tuning & Training KNN ---")
    best_f1, best_pipe, best_cfg = -1.0, None, None
    for k in [5, 9, 15]:
        for w in ["uniform", "distance"]:
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", KNeighborsClassifier(n_neighbors=k, weights=w, n_jobs=-1)),
            ])
            pipe.fit(X_train, y_train)
            va_pred = pipe.predict(X_val)
            f1 = f1_score(y_val, va_pred, average="macro", zero_division=0)
            print(f"  k={k}, weights={w} -> Val Macro F1={f1:.4f}")
            if f1 > best_f1:
                best_f1, best_pipe, best_cfg = f1, pipe, (k, w)

    te_pred = best_pipe.predict(X_test)
    metrics = eval_metrics(y_test, te_pred)
    print(f"  Best KNN {best_cfg} Test Metrics: {metrics}")
    joblib.dump(best_pipe, os.path.join(SAVED_MODELS_DIR, "knn_model.pkl"))
    return metrics


def train_kmeans(X_train, X_val, X_test, y_train, y_val, y_test, le):
    print("\n--- Tuning & Training K-Means (Unsupervised + Majority-Vote Label Mapping) ---")
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(imputer.fit_transform(X_train))
    X_va_s = scaler.transform(imputer.transform(X_val))
    X_te_s = scaler.transform(imputer.transform(X_test))

    y_tr_enc = le.transform(y_train)
    y_va_enc = le.transform(y_val)
    y_te_enc = le.transform(y_test)

    best_f1, best_bundle, best_k = -1.0, None, None
    for k in [9, 15, 24, 32]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        tr_clusters = km.fit_predict(X_tr_s)
        # Majority-vote label mapping per cluster
        cluster_map = np.zeros(k, dtype=int)
        for c in range(k):
            mask = tr_clusters == c
            if mask.any():
                cluster_map[c] = int(np.bincount(y_tr_enc[mask]).argmax())
            else:
                cluster_map[c] = int(np.bincount(y_tr_enc).argmax())

        va_pred = cluster_map[km.predict(X_va_s)]
        f1 = f1_score(y_va_enc, va_pred, average="macro", zero_division=0)
        print(f"  n_clusters={k} -> Val Macro F1={f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_k = k
            best_bundle = {
                "imputer": imputer,
                "scaler": scaler,
                "kmeans": km,
                "cluster_map": cluster_map,
                "class_names": list(le.classes_),
            }

    te_pred = best_bundle["cluster_map"][best_bundle["kmeans"].predict(X_te_s)]
    metrics = eval_metrics(y_te_enc, te_pred)
    print(f"  Best K-Means (k={best_k}) Test Metrics: {metrics}")
    joblib.dump(best_bundle, os.path.join(SAVED_MODELS_DIR, "kmeans_model.pkl"))
    return metrics


def train_svm(X_train, X_val, X_test, y_train, y_val, y_test):
    print("\n--- Tuning & Training SVM (RBF Kernel) ---")
    # Tune C on a stratified 15k subset for fast search, then fit best on full X_train
    X_sub, _, y_sub, _ = train_test_split(X_train, y_train, train_size=15000, random_state=42, stratify=y_train)
    best_f1, best_c = -1.0, 10.0
    for c_val in [1.0, 10.0, 30.0]:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", SVC(C=c_val, kernel="rbf", gamma="scale", cache_size=1000, random_state=42)),
        ])
        pipe.fit(X_sub, y_sub)
        f1 = f1_score(y_val, pipe.predict(X_val), average="macro", zero_division=0)
        print(f"  C={c_val} (15k tune) -> Val Macro F1={f1:.4f}")
        if f1 > best_f1:
            best_f1, best_c = f1, c_val

    final_svm = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", SVC(C=best_c, kernel="rbf", gamma="scale", probability=True, cache_size=1000, random_state=42)),
    ])
    final_svm.fit(X_train, y_train)
    te_pred = final_svm.predict(X_test)
    metrics = eval_metrics(y_test, te_pred)
    print(f"  Full SVM (C={best_c}) Test Metrics: {metrics}")
    joblib.dump(final_svm, os.path.join(SAVED_MODELS_DIR, "svm_model.pkl"))
    return metrics


def train_cnn(epochs=8):
    print("\n--- Training CNN on SDSS Space Images (GALAXY vs STAR) ---")
    classes = ["GALAXY", "STAR"]
    samples = []
    for idx, folder in enumerate(["galaxy", "star"]):
        d = os.path.join(SDSS_IMG_DIR, folder)
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                samples.append((os.path.join(d, fn), idx))

    train_s, temp_s = train_test_split(samples, test_size=0.25, random_state=42, stratify=[s[1] for s in samples])
    val_s, test_s = train_test_split(temp_s, test_size=0.50, random_state=42, stratify=[s[1] for s in temp_s])

    tr_loader = DataLoader(SDSSImageDataset(train_s, 64), batch_size=64, shuffle=True)
    va_loader = DataLoader(SDSSImageDataset(val_s, 64), batch_size=64, shuffle=False)
    te_loader = DataLoader(SDSSImageDataset(test_s, 64), batch_size=64, shuffle=False)

    model = StellarCNN(num_classes=len(classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        va_preds, va_true = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                va_preds.extend(model(xb).argmax(1).tolist())
                va_true.extend(yb.tolist())
        f1 = f1_score(va_true, va_preds, average="macro", zero_division=0)
        print(f"  Epoch {ep}/{epochs} | Val Macro F1: {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    te_preds, te_true = [], []
    with torch.no_grad():
        for xb, yb in te_loader:
            te_preds.extend(model(xb).argmax(1).tolist())
            te_true.extend(yb.tolist())
    metrics = eval_metrics(te_true, te_preds)
    print(f"  CNN Test Metrics ({len(test_s)} images): {metrics}")

    torch.save({
        "state_dict": model.state_dict(),
        "class_names": classes,
        "img_size": 64,
    }, os.path.join(SAVED_MODELS_DIR, "cnn_model.pth"))
    return metrics


if __name__ == "__main__":
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    X_train, X_val, X_test, y_train, y_val, y_test = load_tabular_split()
    le = joblib.load(os.path.join(SAVED_MODELS_DIR, "label_encoder.pkl"))
    mlp_scaler = joblib.load(os.path.join(SAVED_MODELS_DIR, "mlp_scaler.pkl"))

    all_metrics = {}
    all_metrics["LSTM (PyTorch)"] = train_rnn(StellarLSTM, "lstm_model.pth", X_train, X_val, X_test, y_train, y_val, y_test, le, mlp_scaler)
    all_metrics["GRU (PyTorch)"] = train_rnn(StellarGRU, "gru_model.pth", X_train, X_val, X_test, y_train, y_val, y_test, le, mlp_scaler)
    all_metrics["KNN"] = train_knn(X_train, X_val, X_test, y_train, y_val, y_test)
    all_metrics["K-Means"] = train_kmeans(X_train, X_val, X_test, y_train, y_val, y_test, le)
    all_metrics["SVM (RBF)"] = train_svm(X_train, X_val, X_test, y_train, y_val, y_test)
    all_metrics["CNN (SDSS Images)"] = train_cnn(epochs=8)

    out_path = os.path.join(PROCESSED_DATA_DIR, "new_models_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print("\nALL NEW MODELS TRAINED & SAVED:", out_path)
