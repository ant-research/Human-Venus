from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "_common"))
from cli import main

if __name__ == "__main__":
    main('human_mme_project_8D')
