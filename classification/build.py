"""Build one task's datasets: python build.py config/<db>__<task>/

Runs the `build` steps of the task's refit.toml in order, each a script of this repository and its arguments. Every
step waits for its CPU Run, which writes <db>/<task>[-role]/ on the Volume relbench-data; together they make every
dataset the task's configs read.
"""

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent

for step in tomllib.loads((Path(sys.argv[1]) / "refit.toml").read_text())["build"]:
    print("python", *step, flush=True)
    subprocess.run([sys.executable, *step], cwd=ROOT, check=True)
