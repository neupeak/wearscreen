"""Allow invoking the CLI via `python3 -m wearscreen ...`."""
import sys
from .cli import main

if __name__ == "__main__":
    sys.exit(main())
