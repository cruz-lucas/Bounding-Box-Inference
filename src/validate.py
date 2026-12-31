"""Command-line entry point to validate the batches of a matrix run. See docs/validation.md."""

import sys

from bbi.validation import main

if __name__ == "__main__":
    sys.exit(main())
