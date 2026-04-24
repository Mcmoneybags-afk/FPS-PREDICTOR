import json
from pathlib import Path
from enum import Enum
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/admin", tags=["Admin"])

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HARDWARE_DB = DATA_DIR / "hardware_db.json"
GAMES_DB = DATA_DIR / "games_db.json"
BENCHMARKS_DB = DATA_DIR / "benchmarks_db.json"


# --- Auth ---

def verify_admin_key(x_admin_key: Annotated[str, Header()]):
    from app import ADMIN_API_KEY
    if x_admin_key != ADMIN_API_KEY:
        raise HTTPException(status_code=403, detail="Ungueltiger Admin-Key")


# --- JSON helpers ---

def _read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# --- Enums ---

class GameCategory(str, Enum):
    esports = "esports"
    cpu_heavy = "cpu_heavy"
    standard = "standard"


class Resolution(str, Enum):
    r1080p = "1080p"
    r1440p = "1440p"
    r4k = "4k"


# --- Pydantic Models ---

class GpuCreate(BaseModel):
    name: str = Field(..., min_length=1, examples=["NVIDIA GEFORCE RTX 5070"])
    vram_gb: int = Field(..., gt=0, le=128, examples=[12])
    architecture_year: int = Field(..., ge=2000, le=2030, examples=[2025])
    tdp_watts: int = Field(..., gt=0, le=1000, examples=[250])
    core_count: int = Field(..., gt=0, le=100000, examples=[6144])


class CpuCreate(BaseModel):
    name: str = Field(..., min_length=1, examples=["AMD Ryzen 7 9700X"])
    cores: int = Field(..., ge=1, le=128, examples=[8])
    threads: int = Field(..., ge=1, le=256, examples=[16])
    boost_clock_ghz: float = Field(..., ge=1.0, le=10.0, examples=[5.5])
    architecture_year: int = Field(..., ge=2000, le=2030, examples=[2024])
    platform: str = Field(..., min_length=1, examples=["AMD AM5"])
    timespy_score: int | None = Field(None, ge=1000, le=50000, examples=[18500])


class TimespyUpdate(BaseModel):
    timespy_score: int = Field(..., ge=1000, le=50000, examples=[18500])


class GameCreate(BaseModel):
    title: str = Field(..., min_length=1, examples=["Cyberpunk 2077"])
    category: GameCategory = Field(..., examples=["cpu_heavy"])
    engine: str = Field(..., min_length=1, examples=["REDengine 4"])
    release_year: int = Field(..., ge=2000, le=2030, examples=[2020])
    has_ray_tracing: bool = Field(..., examples=[True])


class BenchmarkCreate(BaseModel):
    gpu_name: str = Field(..., min_length=1, examples=["NVIDIA GEFORCE RTX 5070"])
    game_title: str = Field(..., min_length=1, examples=["Cyberpunk 2077"])
    resolution: Resolution = Field(..., examples=["1080p"])
    fps: int = Field(..., ge=1, le=1000, examples=[87])
    source_url: str = Field(..., min_length=1, examples=["https://www.techpowerup.com/..."])


# --- GPU Endpoints ---

@router.post("/hardware/gpu")
def add_gpu(gpu: GpuCreate, x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)
    db = _read_json(HARDWARE_DB)
    key = gpu.name.upper()
    action = "aktualisiert" if key in db["gpus"] else "hinzugefuegt"
    db["gpus"][key] = gpu.model_dump(exclude={"name"})
    _write_json(HARDWARE_DB, db)
    return {"status": "ok", "action": action, "hardware_name": gpu.name, "hardware_type": "gpu"}


@router.get("/hardware/gpu")
def list_gpus(x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)
    db = _read_json(HARDWARE_DB)
    return {"gpus": db["gpus"]}


# --- CPU Endpoints ---

@router.post("/hardware/cpu")
def add_cpu(cpu: CpuCreate, x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)
    db = _read_json(HARDWARE_DB)
    key = cpu.name.upper()
    action = "aktualisiert" if key in db["cpus"] else "hinzugefuegt"
    db["cpus"][key] = cpu.model_dump(exclude={"name"})
    _write_json(HARDWARE_DB, db)
    return {"status": "ok", "action": action, "hardware_name": cpu.name, "hardware_type": "cpu"}


@router.get("/hardware/cpu")
def list_cpus(x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)
    db = _read_json(HARDWARE_DB)
    return {"cpus": db["cpus"]}


@router.patch("/hardware/cpu/{cpu_name}/timespy")
def update_timespy(cpu_name: str, body: TimespyUpdate, x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)
    db = _read_json(HARDWARE_DB)
    key = cpu_name.upper()
    if key not in db["cpus"]:
        raise HTTPException(status_code=404, detail=f"CPU '{cpu_name}' nicht in hardware_db gefunden")
    db["cpus"][key]["timespy_score"] = body.timespy_score
    _write_json(HARDWARE_DB, db)
    return {"status": "updated", "cpu_name": key, "timespy_score": body.timespy_score}


# --- Game Endpoints ---

@router.post("/game")
def add_game(game: GameCreate, x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)
    db = _read_json(GAMES_DB)
    key = game.title.upper()
    action = "aktualisiert" if key in db["games"] else "hinzugefuegt"
    db["games"][key] = game.model_dump(exclude={"title"})
    _write_json(GAMES_DB, db)
    return {"status": "ok", "action": action, "game_title": game.title}


@router.get("/game")
def list_games(x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)
    db = _read_json(GAMES_DB)
    return {"games": db["games"]}


# --- Benchmark Endpoints ---

@router.post("/benchmark")
def add_benchmark(bm: BenchmarkCreate, x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)

    hw_db = _read_json(HARDWARE_DB)
    games_db = _read_json(GAMES_DB)

    if bm.gpu_name.upper() not in hw_db["gpus"]:
        raise HTTPException(status_code=404, detail=f"GPU '{bm.gpu_name}' nicht in hardware_db gefunden")
    if bm.game_title.upper() not in games_db["games"]:
        raise HTTPException(status_code=404, detail=f"Spiel '{bm.game_title}' nicht in games_db gefunden")

    bm_db = _read_json(BENCHMARKS_DB)
    bm_db["benchmarks"].append(bm.model_dump())
    _write_json(BENCHMARKS_DB, bm_db)
    return {"status": "ok", "action": "hinzugefuegt", "benchmark": bm.model_dump()}


@router.get("/benchmark")
def list_benchmarks(x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)
    db = _read_json(BENCHMARKS_DB)
    return {"benchmarks": db["benchmarks"]}
