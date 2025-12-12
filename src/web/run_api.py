"""
Convenience entrypoint for running the FastAPI server.

Usage:
  python -m src.web.run_api
"""

import uvicorn


def main() -> None:
    uvicorn.run(
        "src.web.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )


if __name__ == "__main__":
    main()


