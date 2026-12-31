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
