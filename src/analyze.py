"""Command-line entry point for the figures and tables of a matrix run. See docs/analysis.md."""

import sys

from bbi.analysis import main

if __name__ == "__main__":
    sys.exit(main())
