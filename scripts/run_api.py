from __future__ import annotations

import argparse

import uvicorn

from llm_eval_dashboard.api import build_app

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="artifacts/eval_runs.db")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app = build_app(args.db_path)
    uvicorn.run(app, host=args.host, port=args.port)

if __name__ == "__main__":
    main()
