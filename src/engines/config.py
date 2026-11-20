"""Engine settings without ML imports; relative paths use the project root.

Environment variables: KTP_WEIGHTS_PATH, SIM_WEIGHTS_PATH, KTM_WEIGHTS_PATH,
YOLO_DEVICE and PADDLE_CPU_THREADS. Process variables override the optional .env.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EngineSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8-sig",
        case_sensitive=False,
        extra="ignore",
        frozen=True,
    )

    ktp_weights_path: Path = PROJECT_ROOT / "model/ktp/weights/best.pt"
    sim_weights_path: Path = PROJECT_ROOT / "model/sim/best_sim_yolo26n.pt"
    ktm_weights_path: Path = PROJECT_ROOT / "model/ktm/best_ktm_yolo26n.pt"
    yolo_device: str = "cpu"
    yolo_card_conf: float = Field(default=0.35, gt=0, le=1)
    yolo_field_conf: float = Field(default=0.20, gt=0, le=1)
    paddle_cpu_threads: int = Field(default=4, ge=1)

    @field_validator("ktp_weights_path", "sim_weights_path", "ktm_weights_path", mode="before")
    @classmethod
    def resolve_weights(cls, value: str | Path) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path

    @field_validator("yolo_device")
    @classmethod
    def validate_device(cls, value: str) -> str:
        value = value.strip().lower()
        if not value:
            raise ValueError("YOLO_DEVICE must not be empty")
        return value

    @classmethod
    def from_env(cls, env_file: str | Path | None = PROJECT_ROOT / ".env") -> EngineSettings:
        """Compatibility constructor; None explicitly disables dotenv loading."""
        if env_file is not None:
            env_file = Path(env_file)
            if not env_file.is_absolute():
                env_file = PROJECT_ROOT / env_file
        return cls(_env_file=env_file)
