"""Module execution entrypoint for `python -m pf_plugins.harbor`."""

from __future__ import annotations

import sys

from pf_plugins.harbor.cli import main

if __name__ == "__main__":
    sys.exit(main())
