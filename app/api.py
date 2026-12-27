import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import engine
from app.schemas import ChurnRequest

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("churn")

MAX_BODY = 2048


@asynccontextmanager
async def lifespan(app):
    engine.load()  # fail at startup, not on the first request
    yield


app = FastAPI(title="Churn API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    # Report which field is wrong and why, but never echo the submitted value back.
    errors = []
    for e in exc.errors():
        field = ".".join(str(p) for p in e["loc"] if p != "body") or "request"
        errors.append({"field": field, "message": e["msg"]})
    return JSONResponse({"detail": errors}, status_code=422)


@app.middleware("http")
async def guard(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_BODY:
        return JSONResponse({"detail": "Payload too large"}, status_code=413)

    request_id = uuid.uuid4().hex[:8]
    start = time.perf_counter()
    response = await call_next(request)
    # Log metadata only, never the request body.
    log.info(
        "rid=%s %s %s -> %s %.1fms",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        (time.perf_counter() - start) * 1000,
    )
    return response


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    try:
        _, meta = engine.load()
    except Exception:
        return JSONResponse({"status": "not ready"}, status_code=503)
    return {"status": "ready", "model_version": meta["version"]}


@app.post("/predict")
def predict(body: ChurnRequest):
    return engine.predict(body.model_dump())