from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.config import PROJECT_ROOT


class OcrConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8-sig", extra="ignore"
    )
    MAX_UPLOAD_BYTES: int = Field(default=5_500_000, gt=0)
    MULTIPART_OVERHEAD_BYTES: int = Field(default=65_536, ge=1024)
    MIN_LONG_SIDE: int = Field(default=800, gt=0)
    MIN_SHORT_SIDE: int = Field(default=500, gt=0)
    MAX_IMAGE_PIXELS: int = Field(default=20_000_000, gt=0)
    OCR_MAX_SECONDS: float = Field(default=25, gt=0)
    BUSY_RETRY_AFTER_S: int = Field(default=2, ge=1)
    BLUR_MIN_LAPLACIAN_VAR: float = Field(default=100, ge=0)
    DARK_MAX_MEAN: float = Field(default=60, ge=0, le=255)
    BRIGHT_MIN_MEAN: float = Field(default=200, ge=0, le=255)

    @model_validator(mode="after")
    def valid_thresholds(self):
        if self.DARK_MAX_MEAN >= self.BRIGHT_MIN_MEAN:
            raise ValueError("Dark threshold must be below bright threshold")
        if self.MIN_SHORT_SIDE > self.MIN_LONG_SIDE:
            raise ValueError("MIN_SHORT_SIDE must not exceed MIN_LONG_SIDE")
        return self
