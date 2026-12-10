"""Entry point for the Lipidomics Data Analysis Shiny Application."""
import os
from shiny import run_app

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    try:
        port = int(os.environ.get("PORT", "8000"))
    except ValueError:
        port = 8000
    run_app("app.app:app", port=port, host=host, reload=False)
