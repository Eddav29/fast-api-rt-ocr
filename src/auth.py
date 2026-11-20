import secrets
from typing import Annotated

from fastapi import Request, Security
from fastapi.security import APIKeyHeader

from src.config import Config
from src.exceptions import Unauthorized

service_key_header = APIKeyHeader(name="X-Service-Key", auto_error=False)


def check_service_key(value: str | None, settings: Config) -> None:
    expected = settings.OCR_SERVICE_KEY.get_secret_value()
    if not secrets.compare_digest((value or "").encode(), expected.encode()):
        raise Unauthorized()


async def verify_service_key(
    request: Request,
    value: Annotated[str | None, Security(service_key_header)],
) -> None:
    check_service_key(value, request.app.state.settings)
