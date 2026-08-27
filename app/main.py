from __future__ import annotations

from fastapi import FastAPI

from app.routers.eval import router as eval_router

app = FastAPI(title="STT Evaluator", version="0.2.0")
app.include_router(eval_router)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}
