"""forkmap: where an agent's runs split, and which splits decide whether it succeeds."""

from .sample import sample
from .trace import Run, Step, load, save

__all__ = ["Run", "Step", "load", "save", "sample", "main"]
__version__ = "0.1.0"


def main() -> None:
    import sys

    from .cli import main as _main
    sys.exit(_main())
