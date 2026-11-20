from fastapi import APIRouter, Depends

from src.auth import verify_service_key
from src.ocr.controller import extract
from src.ocr.schemas import ErrorResponse, OcrResponse
from src.ocr.upload import MemoryUploadRoute

router = APIRouter(
    prefix="/ocr",
    tags=["OCR"],
    route_class=MemoryUploadRoute,
    dependencies=[Depends(verify_service_key)],
)
router.add_api_route(
    "/extract",
    extract,
    methods=["POST"],
    response_model=OcrResponse,
    summary="Ekstraksi OCR KTP, SIM, atau KTM",
    responses={code: {"model": ErrorResponse} for code in (401, 413, 415, 422, 500, 503, 504)},
)
