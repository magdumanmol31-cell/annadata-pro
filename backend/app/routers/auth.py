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
