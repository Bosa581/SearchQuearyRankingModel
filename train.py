"""Run the LambdaMART model and TF-IDF baseline, then compare their results."""

import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "Models"


def main():
    """Run both ranking approaches and write the side-by-side evaluation."""
    commands = [
        [sys.executable, str(MODELS_DIR / "model.py")],
        [sys.executable, str(MODELS_DIR / "Baseline.py")],
        [sys.executable, str(MODELS_DIR / "evaluate.py")],
    ]
    for command in commands:
        subprocess.run(command, cwd=PROJECT_DIR, check=True)


if __name__ == "__main__":
    main()
