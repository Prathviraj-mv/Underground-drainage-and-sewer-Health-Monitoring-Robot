import os
from pathlib import Path
import subprocess
import sys


def use_project_python(script):
    """Run this script with its installed dependencies when launched by an IDE."""
    project_env = Path(__file__).resolve().parent / ".venv"
    if Path(sys.prefix).resolve() == project_env.resolve():
        return
    python = project_env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        raise SystemExit(f"Project Python environment not found: {python}. See README.md.")
    # Preserve the script arguments and exit status. subprocess works on Windows
    # without replacing the PyCharm run console or relying on shell activation.
    raise SystemExit(subprocess.call([str(python), str(Path(script).resolve()), *sys.argv[1:]]))
