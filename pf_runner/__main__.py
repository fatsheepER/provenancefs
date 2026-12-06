"""Allow `python -m pf_runner` to invoke the unified runner CLI."""

from pf_runner.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
