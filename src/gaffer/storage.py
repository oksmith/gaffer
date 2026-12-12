import json
from collections.abc import Callable
from pathlib import Path

from gaffer.fpl_client import JSON, ParsedJSON


def _dumps_compact(obj: object) -> str:
    return json.dumps(obj, separators=(",", ":"))


def save_raw(name: str, obj: JSON, raw_dir: Path, *, dumps: Callable[[object], str] = _dumps_compact) -> Path:
    return save_file(raw_dir / f"{name}.json", dumps(obj).encode("utf-8"))


def save_file(path: Path, content: bytes) -> Path:
    """Write `content` to `path` atomically, creating any missing folders."""
    path.parent.mkdir(parents=True, exist_ok=True)

    # In order to avoid ending up with a corrupted file, make sure that the data
    # is fully written to disk before replacing it with the real path.
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)
    return path


def load_raw(name: str, raw_dir: Path) -> ParsedJSON:
    return json.loads((raw_dir / f"{name}.json").read_text(encoding="utf-8"))
