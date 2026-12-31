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
