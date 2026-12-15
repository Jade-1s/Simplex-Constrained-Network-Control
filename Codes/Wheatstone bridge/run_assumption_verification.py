"""Run the shared assumptions stage with the local network parameters."""

from pathlib import Path
import sys


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root.parent))
    from experiment import launch
    launch(root, "assumptions")
