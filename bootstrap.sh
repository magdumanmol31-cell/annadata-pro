#!/usr/bin/env bash
set -e

mkdir -p ml_pipeline backend/app/core backend/app/db backend/app/services backend/app/routers backend/artifacts frontend/src
touch ml_pipeline/__init__.py backend/__init__.py backend/app/__init__.py backend/app/core/__init__.py backend/app/db/__init__.py backend/app/services/__init__.py backend/app/routers/__init__.py

# 1. ML Pipeline: Dataset Generator (150k+ rows)
cat << 'PY' > ml_pipeline/prepare_dataset.py
import argparse, os
import numpy as np
import pandas as pd

CROPS = {
    "rice":      {"N": (80, 20),  "P": (45, 12), "K": (40, 12), "ph": (6.2, 0.6), "temp": (25, 4), "hum": (80, 8),  "rain": (210, 45), "season": "Kharif", "soil": "Alluvial"},
    "wheat":     {"N": (100, 22), "P": (50, 12), "K": (45, 10), "ph": (6.8, 0.5), "temp": (17, 4), "hum": (55, 10), "rain": (65, 25),  "season": "Rabi",   "soil": "Alluvial"},
    "maize":     {"N": (80, 18),  "P": (45, 10), "K": (25, 8),  "ph": (6.4, 0.6), "temp": (24, 4), "hum": (65, 10), "rain": (90, 25),  "season": "Kharif", "soil": "Loamy"},
    "cotton":    {"N": (110, 25), "P": (50, 12), "K": (45, 12), "ph": (7.2, 0.6), "temp": (28, 4), "hum": (60, 10), "rain": (80, 25),  "season": "Kharif", "soil": "Black"},
    "sugarcane": {"N": (140, 25), "P": (60, 15), "K": (60, 15), "ph": (6.8, 0.6), "temp": (28, 4), "hum": (75, 10), "rain": (175, 40), "season": "Annual", "soil": "Alluvial"},
    "soybean":   {"N": (30, 10),  "P": (60, 12), "K": (40, 10), "ph": (6.4, 0.5), "temp": (26, 3), "hum": (68, 9),  "rain": (100, 25), "season": "Kharif", "soil": "Black"},
    "chickpea":  {"N": (30, 10),  "P": (65, 12), "K": (75, 12), "ph": (7.1, 0.5), "temp": (19, 3), "hum": (40, 10), "rain": (50, 15),  "season": "Rabi",   "soil": "Loamy"},
    "mustard":   {"N": (70, 15),  "P": (40, 10), "K": (30, 8),  "ph": (6.9, 0.5), "temp": (16, 3), "hum": (50, 10), "rain": (45, 15),  "season": "Rabi",   "soil": "Sandy"},
    "groundnut": {"N": (25, 8),   "P": (50, 10), "K": (45, 10), "ph": (6.3, 0.5), "temp": (27, 3), "hum": (62, 10), "rain": (75, 20),  "season": "Kharif", "soil": "Red"},
    "millets":   {"N": (40, 12),  "P": (30, 8),  "K": (30, 8),  "ph": (6.5, 0.7), "temp": (30, 4), "hum": (45, 12), "rain": (45, 18),  "season": "Kharif", "soil": "Red"},
}
STATES = ["Maharashtra", "Punjab", "Uttar Pradesh", "Madhya Pradesh", "Karnataka", "Gujarat", "Rajasthan", "Bihar"]
IRRIGATIONS = ["Rainfed", "Canal", "Borewell", "Drip"]

def main(n_rows: int, out_path: str):
    rng = np.random.default_rng(42)
    per_crop = n_rows // len(CROPS)
    chunks = []
    for crop, cfg in CROPS.items():
        chunks.append(pd.DataFrame({
            "N": np.clip(rng.normal(*cfg["N"], per_crop), 5, 220),
            "P": np.clip(rng.normal(*cfg["P"], per_crop), 5, 160),
            "K": np.clip(rng.normal(*cfg["K"], per_crop), 5, 220),
            "ph": np.clip(rng.normal(*cfg["ph"], per_crop), 4.0, 9.2),
            "ec": np.clip(rng.normal(0.55, 0.25, per_crop), 0.05, 3.5),
            "organic_carbon": np.clip(rng.normal(0.6, 0.2, per_crop), 0.1, 2.0),
            "temperature": np.clip(rng.normal(*cfg["temp"], per_crop), 8, 45),
            "humidity": np.clip(rng.normal(*cfg["hum"], per_crop), 15, 99),
            "rainfall": np.clip(rng.normal(*cfg["rain"], per_crop), 10, 400),
            "soil_type": np.where(rng.random(per_crop) < 0.8, cfg["soil"], rng.choice(["Alluvial", "Black", "Red", "Loamy", "Sandy"], per_crop)),
            "season": np.where(rng.random(per_crop) < 0.9, cfg["season"], rng.choice(["Kharif", "Rabi", "Zaid"], per_crop)),
            "state": rng.choice(STATES, per_crop),
            "irrigation_type": rng.choice(IRRIGATIONS, per_crop),
            "label": crop,
        }))
    df = pd.concat(chunks, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Dataset ready: {len(df):,} rows -> {out_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demo-rows", type=int, default=150000)
    p.add_argument("--out", type=str, default="data/agri_large.parquet")
    args = p.parse_args()
    main(args.demo_rows, args.out)
PY

# 2. ML Pipeline: Tabular ResNet DNN
cat << 'PY' > ml_pipeline/model.py
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.BatchNorm1d(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))

class CropResNetDNN(nn.Module):
    def __init__(self, num_features: int, cat_cardinalities: list[int], num_classes: int, hidden_dim: int = 192, num_blocks: int = 2):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(c, min(16, max(4, (c + 1) // 2))) for c in cat_cardinalities])
        in_dim = num_features + sum(e.embedding_dim for e in self.embeddings)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.SiLU())
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_dim) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat([x_num] + embs, dim=1) if embs else x_num
        return self.head(self.blocks(self.in_proj(x)))
PY

# 3. ML Pipeline: Train & Export to ONNX (lightweight for 512MB free cloud hosting)
cat << 'PY' > ml_pipeline/train.py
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
        dynamic_axes={"x_num": {0: "batch"}, "x_cat": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    joblib.dump({
        "num_cols": NUM_COLS, "cat_cols": CAT_COLS, "cat_encoders": cat_encs,
        "medians": medians, "scaler": scaler, "target_encoder": target_enc,
    }, f"{ARTIFACT_DIR}/preprocessors.joblib")
    print(f"Exported ONNX model + preprocessors to {ARTIFACT_DIR} (Macro-F1: {best_f1:.4f})")

if __name__ == "__main__":
    main()
PY

# 4. Backend Requirements & Config
cat << 'TXT' > backend/requirements.txt
fastapi>=0.115.0
uvicorn[standard]>=0.32.0
pydantic[email]>=2.9.0
pydantic-settings>=2.6.0
sqlalchemy>=2.0.36
psycopg[binary]>=3.2.0
pyjwt>=2.9.0
bcrypt>=4.2.0
python-multipart>=0.0.12
httpx>=0.27.0
pymupdf>=1.24.0
pytesseract>=0.3.13
pillow>=10.4.0
scikit-learn>=1.5.0
joblib>=1.4.0
numpy>=1.26.0
onnxruntime>=1.19.0
TXT

cat << 'PY' > backend/app/core/config.py
from pathlib import Path
from pydantic_settings import BaseSettings

BASE_DIR = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    DATABASE_URL: str = "sqlite:///./annadata_local.db"
    JWT_SECRET: str = "dev-secret-change-in-production-32-chars"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440
    ALLOWED_ORIGINS: str = "*"
    MODEL_ONNX_PATH: str = str(BASE_DIR / "artifacts" / "crop_resnet.onnx")
    PREPROCESSORS_PATH: str = str(BASE_DIR / "artifacts" / "preprocessors.joblib")

    class Config:
        env_file = ".env"

settings = Settings()
PY

cat << 'PY' > backend/app/db/database.py
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from backend.app.core.config import settings

connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    db = SessionLocal()
    try: yield db
    finally: db.close()
PY

cat << 'PY' > backend/app/db/models.py
from datetime import datetime
from sqlalchemy import String, Float, ForeignKey, DateTime, Text, JSON
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase): pass

class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    full_name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(180), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    farms: Mapped[list["Farm"]] = relationship(back_populates="owner", cascade="all, delete-orphan")

class Farm(Base):
    __tablename__ = "farms"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(120))
    state: Mapped[str] = mapped_column(String(80))
    district: Mapped[str] = mapped_column(String(80))
    latitude: Mapped[float] = mapped_column(Float, default=19.076)
    longitude: Mapped[float] = mapped_column(Float, default=72.877)
    acreage: Mapped[float] = mapped_column(Float)
    soil_type: Mapped[str] = mapped_column(String(60))
    irrigation_type: Mapped[str] = mapped_column(String(60))
    owner: Mapped["User"] = relationship(back_populates="farms")

class SoilReport(Base):
    __tablename__ = "soil_reports"
    id: Mapped[int] = mapped_column(primary_key=True)
    farm_id: Mapped[int] = mapped_column(ForeignKey("farms.id", ondelete="CASCADE"))
    nitrogen: Mapped[float] = mapped_column(Float)
    phosphorus: Mapped[float] = mapped_column(Float)
    potassium: Mapped[float] = mapped_column(Float)
    ph: Mapped[float] = mapped_column(Float)
    ec: Mapped[float] = mapped_column(Float, default=0.5)
    organic_carbon: Mapped[float] = mapped_column(Float, default=0.6)
    raw_ocr_text: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

class RecommendationLog(Base):
    __tablename__ = "recommendations"
    id: Mapped[int] = mapped_column(primary_key=True)
    farm_id: Mapped[int] = mapped_column(ForeignKey("farms.id", ondelete="CASCADE"))
    season: Mapped[str] = mapped_column(String(40))
    top_crops: Mapped[dict] = mapped_column(JSON)
    weather_summary: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

class FarmExpense(Base):
    __tablename__ = "farm_expenses"
    id: Mapped[int] = mapped_column(primary_key=True)
    farm_id: Mapped[int] = mapped_column(ForeignKey("farms.id", ondelete="CASCADE"))
    category: Mapped[str] = mapped_column(String(80))
    amount_inr: Mapped[float] = mapped_column(Float)
    revenue_inr: Mapped[float] = mapped_column(Float, default=0.0)
    notes: Mapped[str] = mapped_column(String(255), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
PY

cat << 'PY' > backend/app/core/security.py
from datetime import datetime, timedelta, timezone
import bcrypt, jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session
from backend.app.core.config import settings
from backend.app.db.database import get_db
from backend.app.db.models import User

bearer = HTTPBearer()

def hash_password(p: str) -> str:
    return bcrypt.hashpw(p.encode(), bcrypt.gensalt()).decode()

def verify_password(p: str, h: str) -> bool:
    return bcrypt.checkpw(p.encode(), h.encode())

def create_access_token(uid: int) -> str:
    exp = datetime.now(timezone.utc) + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    return jwt.encode({"sub": str(uid), "exp": exp}, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)

def get_current_user(creds: HTTPAuthorizationCredentials = Depends(bearer), db: Session = Depends(get_db)) -> User:
    try:
        uid = int(jwt.decode(creds.credentials, settings.JWT_SECRET, algorithms=[settings.JWT_ALGORITHM])["sub"])
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    user = db.query(User).filter(User.id == uid).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user
PY

cat << 'PY' > backend/app/services/ocr_service.py
import io, re, fitz, pytesseract
from PIL import Image

PATTERNS = {
    "nitrogen": r"(?:nitrogen|\bN\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "phosphorus": r"(?:phosphorus|\bP\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "potassium": r"(?:potassium|\bK\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "ph": r"(?:\bpH\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "ec": r"(?:\bEC\b|conductivity)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "organic_carbon": r"(?:organic\s*carbon|\bOC\b)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
}

def extract_soil_values(file_bytes: bytes, filename: str) -> dict:
    text = ""
    if filename.lower().endswith(".pdf"):
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page in doc:
            t = page.get_text().strip()
            if t: text += "\n" + t
            else:
                pix = page.get_pixmap(dpi=220)
                text += "\n" + pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))))
    else:
        text = pytesseract.image_to_string(Image.open(io.BytesIO(file_bytes)))
    extracted = {k: (float(m.group(1)) if (m := re.search(pat, text, re.I)) else None) for k, pat in PATTERNS.items()}
    return {"extracted": extracted, "raw_text": text[:2000]}
PY

cat << 'PY' > backend/app/services/weather_service.py
import httpx

async def fetch_farm_weather(lat: float, lon: float) -> dict:
    params = {"latitude": lat, "longitude": lon, "daily": "temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum", "forecast_days": 7, "timezone": "Asia/Kolkata"}
    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            r = await client.get("https://api.open-meteo.com/v1/forecast", params=params)
            r.raise_for_status()
            d = r.json()["daily"]
            t = sum(d["temperature_2m_mean"]) / len(d["temperature_2m_mean"])
            h = sum(d["relative_humidity_2m_mean"]) / len(d["relative_humidity_2m_mean"])
            rain = sum(d["precipitation_sum"])
            risk = "High Rainfall Risk" if rain > 120 else ("Heat Stress Risk" if t > 37 else "Favorable")
            return {"temperature": round(t, 2), "humidity": round(h, 2), "rainfall_7d": round(rain, 2), "risk_flag": risk, "source": "open-meteo"}
    except Exception:
        return {"temperature": 26.0, "humidity": 65.0, "rainfall_7d": 50.0, "risk_flag": "Seasonal baseline", "source": "fallback"}
PY

cat << 'PY' > backend/app/services/dnn_service.py
import joblib
import numpy as np
import onnxruntime as ort

HIGH_WATER_CROPS = {"rice", "sugarcane"}

class CropDecisionEngine:
    def __init__(self, onnx_path: str, prep_path: str):
        self.meta = joblib.load(prep_path)
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    def recommend_top_3(self, inputs: dict, irrigation_type: str) -> list[dict]:
        med = self.meta["medians"]
        xn = self.meta["scaler"].transform(np.array([[float(inputs.get(c, med[c])) for c in self.meta["num_cols"]]], dtype=np.float32)).astype(np.float32)
        xc = np.array([[self.meta["cat_encoders"][c].get(str(inputs.get(c, "UNKNOWN")), 0) for c in self.meta["cat_cols"]]], dtype=np.int64)
        logits = self.session.run(["logits"], {"x_num": xn, "x_cat": xc})[0][0]
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / exp_l.sum()
        classes = self.meta["target_encoder"].classes_
        out = []
        for idx in np.argsort(probs)[::-1][:3]:
            crop = str(classes[idx])
            warn = "High water need—verify irrigation" if crop.lower() in HIGH_WATER_CROPS and irrigation_type == "Rainfed" else "Suitable for current water access"
            out.append({"crop": crop, "suitability_score": round(float(probs[idx]) * 100, 2), "water_note": warn})
        return out
PY

# 5. Routers & Main
cat << 'PY' > backend/app/routers/auth.py
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session
from backend.app.core.security import hash_password, verify_password, create_access_token, get_current_user
from backend.app.db.database import get_db
from backend.app.db.models import User

router = APIRouter(prefix="/api/auth", tags=["Auth"])

class RegisterReq(BaseModel):
    full_name: str; email: EmailStr; password: str

class LoginReq(BaseModel):
    email: EmailStr; password: str

@router.post("/register")
def register(req: RegisterReq, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == req.email).first():
        raise HTTPException(status_code=400, detail="Email already registered")
    u = User(full_name=req.full_name, email=req.email, password_hash=hash_password(req.password))
    db.add(u); db.commit(); db.refresh(u)
    return {"access_token": create_access_token(u.id), "token_type": "bearer", "user": {"id": u.id, "full_name": u.full_name, "email": u.email}}

@router.post("/login")
def login(req: LoginReq, db: Session = Depends(get_db)):
    u = db.query(User).filter(User.email == req.email).first()
    if not u or not verify_password(req.password, u.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return {"access_token": create_access_token(u.id), "token_type": "bearer", "user": {"id": u.id, "full_name": u.full_name, "email": u.email}}

@router.get("/me")
def me(u: User = Depends(get_current_user)):
    return {"id": u.id, "full_name": u.full_name, "email": u.email}
PY

cat << 'PY' > backend/app/routers/farms.py
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from pydantic import BaseModel
from sqlalchemy.orm import Session
from backend.app.core.security import get_current_user
from backend.app.db.database import get_db
from backend.app.db.models import User, Farm, SoilReport
from backend.app.services.ocr_service import extract_soil_values

router = APIRouter(prefix="/api/farms", tags=["Farms"])

class FarmCreate(BaseModel):
    name: str; state: str; district: str; latitude: float = 19.076; longitude: float = 72.877
    acreage: float; soil_type: str; irrigation_type: str

class SoilCreate(BaseModel):
    nitrogen: float; phosphorus: float; potassium: float; ph: float; ec: float = 0.5; organic_carbon: float = 0.6; raw_ocr_text: str = ""

def _farm(fid: int, uid: int, db: Session) -> Farm:
    f = db.query(Farm).filter(Farm.id == fid, Farm.user_id == uid).first()
    if not f: raise HTTPException(status_code=404, detail="Farm not found")
    return f

@router.get("")
def list_farms(u: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return db.query(Farm).filter(Farm.user_id == u.id).all()

@router.post("")
def create_farm(req: FarmCreate, u: User = Depends(get_current_user), db: Session = Depends(get_db)):
    f = Farm(user_id=u.id, **req.model_dump())
    db.add(f); db.commit(); db.refresh(f); return f

@router.post("/{farm_id}/soil-ocr")
async def soil_ocr(farm_id: int, file: UploadFile = File(...), u: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _farm(farm_id, u.id, db)
    return extract_soil_values(await file.read(), file.filename or "report.pdf")

@router.post("/{farm_id}/soil-reports")
def save_soil(farm_id: int, req: SoilCreate, u: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _farm(farm_id, u.id, db)
    r = SoilReport(farm_id=farm_id, **req.model_dump())
    db.add(r); db.commit(); db.refresh(r); return r
PY

cat << 'PY' > backend/app/routers/recommend.py
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.orm import Session
from backend.app.core.security import get_current_user
from backend.app.db.database import get_db
from backend.app.db.models import User, Farm, SoilReport, RecommendationLog
from backend.app.services.weather_service import fetch_farm_weather

router = APIRouter(prefix="/api/recommend", tags=["Recommend"])

class RecReq(BaseModel):
    season: str = "Kharif"

@router.post("/{farm_id}")
async def recommend(farm_id: int, req: RecReq, request: Request, u: User = Depends(get_current_user), db: Session = Depends(get_db)):
    farm = db.query(Farm).filter(Farm.id == farm_id, Farm.user_id == u.id).first()
    if not farm: raise HTTPException(status_code=404, detail="Farm not found")
    soil = db.query(SoilReport).filter(SoilReport.farm_id == farm_id).order_by(SoilReport.created_at.desc()).first()
    if not soil: raise HTTPException(status_code=400, detail="Save a soil report first")
    eng = getattr(request.app.state, "dnn_engine", None)
    if not eng: raise HTTPException(status_code=503, detail="ONNX model not found")
    weather = await fetch_farm_weather(farm.latitude, farm.longitude)
    top = eng.recommend_top_3({
        "N": soil.nitrogen, "P": soil.phosphorus, "K": soil.potassium, "ph": soil.ph,
        "ec": soil.ec, "organic_carbon": soil.organic_carbon,
        "temperature": weather["temperature"], "humidity": weather["humidity"],
        "rainfall": max(weather["rainfall_7d"] * 2.5, 35.0),
        "soil_type": farm.soil_type, "season": req.season, "state": farm.state, "irrigation_type": farm.irrigation_type,
    }, farm.irrigation_type)
    db.add(RecommendationLog(farm_id=farm.id, season=req.season, top_crops={"items": top}, weather_summary=weather))
    db.commit()
    return {"farm_name": farm.name, "season": req.season, "weather": weather, "recommendations": top}
PY

cat << 'PY' > backend/app/routers/finance.py
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from backend.app.core.security import get_current_user
from backend.app.db.database import get_db
from backend.app.db.models import User, Farm, FarmExpense

router = APIRouter(prefix="/api/finance", tags=["Finance"])

class ExpReq(BaseModel):
    category: str; amount_inr: float; revenue_inr: float = 0.0; notes: str = ""

@router.get("/{farm_id}")
def get_fin(farm_id: int, u: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not db.query(Farm).filter(Farm.id == farm_id, Farm.user_id == u.id).first():
        raise HTTPException(status_code=404, detail="Farm not found")
    rows = db.query(FarmExpense).filter(FarmExpense.farm_id == farm_id).order_by(FarmExpense.created_at.desc()).all()
    exp, rev = sum(r.amount_inr for r in rows), sum(r.revenue_inr for r in rows)
    return {"expenses": rows, "summary": {"total_expense": round(exp, 2), "total_revenue": round(rev, 2), "net_profit": round(rev - exp, 2)}}

@router.post("/{farm_id}")
def add_fin(farm_id: int, req: ExpReq, u: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not db.query(Farm).filter(Farm.id == farm_id, Farm.user_id == u.id).first():
        raise HTTPException(status_code=404, detail="Farm not found")
    item = FarmExpense(farm_id=farm_id, **req.model_dump())
    db.add(item); db.commit(); db.refresh(item); return item
PY

cat << 'PY' > backend/app/main.py
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.core.config import settings
from backend.app.db.database import engine
from backend.app.db.models import Base
from backend.app.services.dnn_service import CropDecisionEngine
from backend.app.routers import auth, farms, recommend, finance

@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    if os.path.exists(settings.MODEL_ONNX_PATH) and os.path.exists(settings.PREPROCESSORS_PATH):
        app.state.dnn_engine = CropDecisionEngine(settings.MODEL_ONNX_PATH, settings.PREPROCESSORS_PATH)
    else:
        app.state.dnn_engine = None
    yield

app = FastAPI(title="Annadata Pro API", version="2.0.0", lifespan=lifespan)
origins = ["*"] if settings.ALLOWED_ORIGINS.strip() == "*" else [o.strip() for o in settings.ALLOWED_ORIGINS.split(",")]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
app.include_router(auth.router); app.include_router(farms.router); app.include_router(recommend.router); app.include_router(finance.router)

@app.get("/health")
def health(): return {"status": "ok", "model_loaded": app.state.dnn_engine is not None}
PY

# 6. Dockerfiles & Compose
cat << 'DOCKER' > backend/Dockerfile
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend /app/backend
ENV PYTHONPATH=/app
EXPOSE 8000
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
DOCKER

cat << 'NGINX' > frontend/nginx.conf
server {
    listen 80;
    root /usr/share/nginx/html;
    index index.html;
    location / { try_files $uri $uri/ /index.html; }
}
NGINX

cat << 'DOCKER' > frontend/Dockerfile
FROM node:20-alpine AS builder
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
ARG VITE_API_BASE_URL
ENV VITE_API_BASE_URL=$VITE_API_BASE_URL
RUN npm run build

FROM nginx:alpine
COPY --from=builder /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
DOCKER

# 7. Frontend React + Tailwind + Recharts
cat << 'JSON' > frontend/package.json
{
  "name": "annadata-pro-web",
  "private": true,
  "version": "2.0.0",
  "type": "module",
  "scripts": { "dev": "vite", "build": "tsc -b && vite build" },
  "dependencies": { "lucide-react": "^0.453.0", "react": "^18.3.1", "react-dom": "^18.3.1", "recharts": "^2.13.3" },
  "devDependencies": { "@types/react": "^18.3.12", "@types/react-dom": "^18.3.1", "@vitejs/plugin-react": "^4.3.3", "autoprefixer": "^10.4.20", "postcss": "^10.4.20", "tailwindcss": "^3.4.14", "typescript": "^5.6.3", "vite": "^5.4.10" }
}
JSON

cat << 'JS' > frontend/tailwind.config.js
export default { content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"], theme: { extend: {} }, plugins: [] };
JS
cat << 'JS' > frontend/postcss.config.js
export default { plugins: { tailwindcss: {}, autoprefixer: {} } };
JS
cat << 'TS' > frontend/vite.config.ts
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
export default defineConfig({ plugins: [react()] });
TS
cat << 'JSON' > frontend/tsconfig.json
{"compilerOptions":{"target":"ES2020","useDefineForClassFields":true,"lib":["ES2020","DOM","DOM.Iterable"],"module":"ESNext","skipLibCheck":true,"moduleResolution":"bundler","allowImportingTsExtensions":true,"isolatedModules":true,"noEmit":true,"jsx":"react-jsx","strict":false},"include":["src"]}
JSON

cat << 'HTML' > frontend/index.html
<!doctype html><html lang="en"><head><meta charset="UTF-8"/><meta name="viewport" content="width=device-width, initial-scale=1.0"/><title>Annadata Pro</title></head><body class="bg-slate-50"><div id="root"></div><script type="module" src="/src/main.tsx"></script></body></html>
HTML
cat << 'CSS' > frontend/src/index.css
@tailwind base;
@tailwind components;
@tailwind utilities;
CSS
cat << 'TSX' > frontend/src/main.tsx
import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./index.css";
ReactDOM.createRoot(document.getElementById("root")!).render(<React.StrictMode><App /></React.StrictMode>);
TSX
cat << 'TS' > frontend/src/api.ts
const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";
export async function apiRequest(path: string, options: RequestInit = {}) {
  const token = localStorage.getItem("token");
  const headers = new Headers(options.headers || {});
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (!(options.body instanceof FormData) && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "Request failed");
  return data;
}
TS

echo "Project scaffold created! Next: train DNN -> export ONNX."
