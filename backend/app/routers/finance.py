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
