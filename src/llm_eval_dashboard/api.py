from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel

from .service import compare_runs_service, get_run_cases_service, get_run_service, list_runs_service

class Settings(BaseModel):
    db_path: str = "artifacts/eval_runs.db"

def build_app(db_path: str | Path = "artifacts/eval_runs.db") -> FastAPI:
    app = FastAPI(title="LLM Eval Dashboard API", version="0.1.0")
    settings = Settings(db_path=str(db_path))

    def get_settings() -> Settings:
        return settings

    @app.get("/health")
    def health(settings: Settings = Depends(get_settings)):
        return {"status": "ok", "db_path": settings.db_path}

    @app.get("/runs")
    def list_runs_endpoint(settings: Settings = Depends(get_settings)):
        return {"runs": list_runs_service(settings.db_path)}

    @app.get("/runs/{run_id}")
    def get_run_endpoint(run_id: int, settings: Settings = Depends(get_settings)):
        run = get_run_service(settings.db_path, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="run not found")
        return run

    @app.get("/runs/{run_id}/cases")
    def get_run_cases_endpoint(
        run_id: int,
        settings: Settings = Depends(get_settings),
        only_failures: bool = False,
        tag: str | None = None,
    ):
        run = get_run_service(settings.db_path, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="run not found")
        return {"run_id": run_id, "cases": get_run_cases_service(settings.db_path, run_id, only_failures=only_failures, tag=tag)}

    @app.get("/compare")
    def compare_runs_endpoint(
        baseline_run_id: Annotated[int, Query()],
        candidate_run_id: Annotated[int, Query()],
        policy_path: str | None = None,
        settings: Settings = Depends(get_settings),
    ):
        return compare_runs_service(
            settings.db_path,
            baseline_run_id=baseline_run_id,
            candidate_run_id=candidate_run_id,
            policy_path=policy_path,
        )

    return app
