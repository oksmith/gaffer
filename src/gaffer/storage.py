import json
from collections.abc import Callable
from pathlib import Path

from gaffer.fpl_client import JSON, ParsedJSON


def _dumps_compact(obj: object) -> str:
    return json.dumps(obj, separators=(",", ":"))


def save_raw(name: str, obj: JSON, raw_dir: Path, *, dumps: Callable[[object], str] = _dumps_compact) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{name}.json"

    # In order to avoid ending up with a corrupted file, make sure that the data
    # is fully written to disk before replacing it with the real path.
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(dumps(obj), encoding="utf-8")
    tmp.replace(path)
    return path


def load_raw(name: str, raw_dir: Path) -> ParsedJSON:
    return json.loads((raw_dir / f"{name}.json").read_text(encoding="utf-8"))
