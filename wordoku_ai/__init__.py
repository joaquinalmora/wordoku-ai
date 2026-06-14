"""Import shim for running the research scaffold directly from the repo.

The package implementation lives under ``src/wordoku_ai`` for builds, while this
shim lets commands like ``python -m wordoku_ai.data`` work from the repository
root without requiring an editable install.
"""

from __future__ import annotations

from pathlib import Path
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)

_src_package = Path(__file__).resolve().parent.parent / "src" / "wordoku_ai"
if _src_package.is_dir():
    __path__.append(str(_src_package))

__all__ = []
