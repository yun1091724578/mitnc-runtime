"""Allow execution via `python -m mitnc_runtime`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
