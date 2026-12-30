"""Single-coil knee MRI reconstruction with conditional diffusion and Haar guidance."""

from pathlib import Path


def code_dir():
    """Resolve CLI defaults from the repository root or its Code subdirectory."""
    return Path("Code") if Path("Code/src/knee_mri").is_dir() else Path(".")
