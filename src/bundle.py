"""Command-line entry point to build and verify the evidence bundle. See docs/reproduction.md."""

import sys

from bbi.bundle import main

if __name__ == "__main__":
    sys.exit(main())
