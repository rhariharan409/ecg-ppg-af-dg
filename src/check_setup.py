"""Verify Python environment, package imports, PyTorch/CUDA, and project folders."""

import importlib
from pathlib import Path
import sys

REQUIRED_PACKAGES = [
    "numpy",
    "scipy",
    "pandas",
    "wfdb",
    "sklearn",
    "matplotlib",
    "seaborn",
    "streamlit",
    "torch",
]

REQUIRED_FOLDERS = [
    "data/raw",
    "data/processed",
    "src",
    "notebooks",
    "results",
    "app",
    "checkpoints",
]


def main() -> int:
    """Run environment and directory checks and print a summary."""
    print(f"Python version: {sys.version.split()[0]} ({sys.executable})")
    print("\nChecking packages:")

    missing_packages: list[str] = []
    torch_module = None

    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            print(f"  {pkg}: OK")
            if pkg == "torch":
                torch_module = mod
        except Exception as exc:
            print(f"  {pkg}: FAILED ({exc})")
            missing_packages.append(pkg)

    print("\nPyTorch & CUDA:")
    if torch_module is not None:
        print(f"  torch version: {torch_module.__version__}")
        print(f"  CUDA available: {torch_module.cuda.is_available()}")
    else:
        print("  torch version: unavailable (import failed)")
        print("  CUDA available: unavailable (import failed)")

    project_root = Path(__file__).resolve().parent.parent
    print("\nChecking project folders:")
    missing_folders: list[str] = []

    for folder in REQUIRED_FOLDERS:
        folder_path = project_root / folder
        if folder_path.is_dir():
            print(f"  {folder}: OK")
        else:
            print(f"  {folder}: MISSING")
            missing_folders.append(folder)

    print()
    if not missing_packages and not missing_folders:
        print("Setup complete")
        return 0

    print("Setup incomplete. Missing items:")
    for pkg in missing_packages:
        print(f"  - Package: {pkg}")
    for folder in missing_folders:
        print(f"  - Folder: {folder}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
