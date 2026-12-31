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
