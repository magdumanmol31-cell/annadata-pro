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
