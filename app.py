import os

from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv()

ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
DAILY_OPENAI_LIMIT = int(os.getenv("DAILY_OPENAI_LIMIT", "500"))

app = FastAPI(
    title="FPS Predictor API",
    description="ML-basierte FPS-Vorhersage auf Basis von Hardware-Specs und Benchmark-Daten",
    version="0.2.0",
)

from admin.endpoints import router as admin_router
from admin.research import router as research_router
app.include_router(admin_router)
app.include_router(research_router)


@app.get("/")
def root():
    return {
        "service": "fps-predictor",
        "version": "0.2.0",
        "status": "Phase 2 — Datensammlung & Research",
    }
