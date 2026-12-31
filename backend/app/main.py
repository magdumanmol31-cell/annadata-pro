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
