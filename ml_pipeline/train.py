import os, joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from ml_pipeline.model import CropResNetDNN

DATA_PATH = os.getenv("AGRI_DATASET_PATH", "data/agri_large.parquet")
ARTIFACT_DIR = os.getenv("ARTIFACT_DIR", "backend/artifacts")
NUM_COLS = ["N", "P", "K", "ph", "ec", "organic_carbon", "temperature", "humidity", "rainfall"]
CAT_COLS = ["soil_type", "season", "state", "irrigation_type"]

class AgriDS(Dataset):
    def __init__(self, xn, xc, y):
        self.xn = torch.tensor(xn, dtype=torch.float32)
        self.xc = torch.tensor(xc, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.xn[i], self.xc[i], self.y[i]

def encode_cats(df, cols, encs=None):
    fit = encs is None
    if fit: encs = {}
    out = np.zeros((len(df), len(cols)), dtype=np.int64)
    for i, c in enumerate(cols):
        s = df[c].fillna("UNKNOWN").astype(str)
        if fit: encs[c] = {v: idx + 1 for idx, v in enumerate(sorted(s.unique()))}
        out[:, i] = s.map(lambda v: encs[c].get(v, 0)).values
    return out, encs

def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_parquet(DATA_PATH) if DATA_PATH.endswith(".parquet") else pd.read_csv(DATA_PATH)
    target_enc = LabelEncoder()
    y = target_enc.fit_transform(df["label"].astype(str))
    itr, iva = train_test_split(np.arange(len(df)), test_size=0.15, stratify=y, random_state=42)
    df_tr, df_va, y_tr, y_va = df.iloc[itr], df.iloc[iva], y[itr], y[iva]

    medians = df_tr[NUM_COLS].median().to_dict()
    scaler = StandardScaler()
    xn_tr = scaler.fit_transform(df_tr[NUM_COLS].fillna(medians))
    xn_va = scaler.transform(df_va[NUM_COLS].fillna(medians))
    xc_tr, cat_encs = encode_cats(df_tr, CAT_COLS)
    xc_va, _ = encode_cats(df_va, CAT_COLS, cat_encs)
    cards = [len(cat_encs[c]) + 1 for c in CAT_COLS]

    tr_dl = DataLoader(AgriDS(xn_tr, xc_tr, y_tr), batch_size=2048, shuffle=True)
    va_dl = DataLoader(AgriDS(xn_va, xc_va, y_va), batch_size=2048)

    w = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    model = CropResNetDNN(len(NUM_COLS), cards, len(target_enc.classes_)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    best_f1 = -1.0
    for epoch in range(1, 16):
        model.train()
        for xn, xc, yb in tr_dl:
            opt.zero_grad()
            loss = crit(model(xn.to(device), xc.to(device)), yb.to(device))
            loss.backward()
            opt.step()
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for xn, xc, yb in va_dl:
                preds.append(model(xn.to(device), xc.to(device)).argmax(1).cpu().numpy())
                trues.append(yb.numpy())
        yp, yt = np.concatenate(preds), np.concatenate(trues)
        f1 = f1_score(yt, yp, average="macro")
        print(f"Epoch {epoch:02d} | Val Acc: {(yp == yt).mean():.4f} | Macro-F1: {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), f"{ARTIFACT_DIR}/crop_resnet.pt")

    model.load_state_dict(torch.load(f"{ARTIFACT_DIR}/crop_resnet.pt", map_location="cpu", weights_only=True))
    model.cpu().eval()
    torch.onnx.export(
        model,
        (torch.randn(1, len(NUM_COLS)), torch.zeros(1, len(CAT_COLS), dtype=torch.long)),
        f"{ARTIFACT_DIR}/crop_resnet.onnx",
        input_names=["x_num", "x_cat"], output_names=["logits"],
        
        opset_version=18,
    )
    joblib.dump({
        "num_cols": NUM_COLS, "cat_cols": CAT_COLS, "cat_encoders": cat_encs,
        "medians": medians, "scaler": scaler, "target_encoder": target_enc,
    }, f"{ARTIFACT_DIR}/preprocessors.joblib")
    print(f"Exported ONNX model + preprocessors to {ARTIFACT_DIR} (Macro-F1: {best_f1:.4f})")

if __name__ == "__main__":
    main()
