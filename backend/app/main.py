import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Security: rate limiting + hardened CORS
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address, default_limits=["60/minute"])
# Browser origins allowed to call the API; set ALLOWED_ORIGINS (comma-separated) for a deployed frontend.
_allowed = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:8000")
ALLOWED_ORIGINS = [o.strip() for o in _allowed.split(",") if o.strip()]

JOBS_PATH = os.getenv("JOBS_PATH", "data/jobs.jsonl")


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.service import Ranker
    app.state.ranker = Ranker(JOBS_PATH)
    yield


app = FastAPI(
    title="SignalRank API",
    description="CV -> BM25 + MiniLM -> rank fusion -> cross-encoder rerank -> ranked jobs.",
    version="0.2.0",
    lifespan=lifespan,
)

app.state.limiter = limiter

@app.exception_handler(RateLimitExceeded)
async def _rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded. Try again later."})

@app.middleware("http")
async def _security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    resp.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    if request.url.path not in ("/docs", "/redoc", "/openapi.json"):
        resp.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
    # HSTS only when not localhost (Pages/HF are HTTPS)
    if "https://" in str(request.url) or request.headers.get("x-forwarded-proto") == "https":
        resp.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return resp

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


MAX_CV_CHARS = 20_000
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


def _extract_pdf_text(file_bytes: bytes) -> str:
    try:
        import io

        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(file_bytes)).pages)
    except Exception as e:
        raise HTTPException(400, f"PDF parse failed: {e}") from e


def _check_cv(text: str) -> str:
    text = text.strip()
    if len(text) < 20:
        raise HTTPException(400, "CV text too short (min 20 characters)")
    if len(text) > MAX_CV_CHARS:
        raise HTTPException(400, f"CV text too long (max {MAX_CV_CHARS} characters)")
    return text


class RankRequest(BaseModel):
    cv_text: str
    k: int = 10
    rerank_depth: int = 20


def _rank(request: Request, text: str, k: int, rerank_depth: int) -> dict:
    if not 1 <= k <= 50:
        raise HTTPException(400, "k must be between 1 and 50")
    return request.app.state.ranker.rank(_check_cv(text), k=k, rerank_depth=rerank_depth)


@app.get("/health")
def health(request: Request):
    r = request.app.state.ranker
    return {"status": "ok", "jobs": len(r.jobs), "reranker_available": r.has_reranker}


@app.post("/rank")
@limiter.limit("30/minute")
def rank(request: Request, req: RankRequest):
    return _rank(request, req.cv_text, req.k, req.rerank_depth)


@app.post("/rank/file")
@limiter.limit("30/minute")
async def rank_file(request: Request, cv_file: UploadFile = File(...), k: int = Form(10), rerank_depth: int = Form(20)):
    data = await cv_file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 5 MB)")
    name = (cv_file.filename or "").lower()
    text = _extract_pdf_text(data) if name.endswith(".pdf") else data.decode("utf-8", errors="ignore")
    return _rank(request, text, k, rerank_depth)


@app.get("/results")
def results():
    """Benchmark summaries from artifacts/, without per-query scores. The UI shows exactly these numbers."""
    art = Path("artifacts")
    out = {}
    for key, files in {"beir": "beir_*.json", "latency": "latency_*.json", "cvjob": "cvjob.json"}.items():
        out[key] = []
        for p in sorted(art.glob(files)):
            d = json.loads(p.read_text(encoding="utf-8"))
            if key == "cvjob":
                for direction in ("resume_to_jobs", "job_to_resumes"):
                    d[direction].pop("per_query", None)
            d.pop("per_query", None)
            out[key].append({"file": p.name, **d})
    return out


@app.get("/example-cv")
def example_cv():
    p = Path("data/sample/cv_sample.txt")
    if not p.exists():
        raise HTTPException(404, "no example CV in this deployment")
    return {"text": p.read_text(encoding="utf-8")}
