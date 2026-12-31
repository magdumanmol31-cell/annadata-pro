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
