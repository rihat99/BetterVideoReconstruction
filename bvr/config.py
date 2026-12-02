"""The one configuration loader.

`configs/bvr.toml` holds every default once. A delta file names
`base = "configs/bvr.toml"` (or another delta, by its path from the repository root)
and lists only what it changes. `load` lays a delta over its base table by table. It
raises `ConfigError`, before any compute, for a key or a table the base does not
have, a value of another type than the base's, a file without a base, and a base
cycle. Code reads `config["chamfer"]["sat_m"]`: no default lives outside the base
file. A dataset tool's settings (`bvr_datasets/*/configs/`) end a chain of their own:
`load(delta, defaults=<the tool's file>)`.

A table named `weights` is the one place where a delta may add a key: a term that a
stage's table does not name is off in that stage, and a name that is no term of the
stage raises when its problem is built.
"""

from __future__ import annotations

import difflib
import tomllib
from collections.abc import Iterable
from pathlib import Path

from bvr.paths import REPO_ROOT

# The file every config chain ends at.
BASE = REPO_ROOT / "configs" / "bvr.toml"


class ConfigError(Exception):
    """A config file that cannot be laid over the defaults."""


def load(path: str | Path | None = None, *, defaults: Path = BASE) -> dict:
    """Return the defaults with the delta at `path` laid over them.

    Args:
        path: A delta file. None gives the defaults alone.
        defaults: The file the chain ends at: `configs/bvr.toml`, or a dataset
            tool's own settings.

    Returns:
        The resolved configuration.

    Raises:
        ConfigError: A file of the chain is missing, does not parse or has no base,
            the chain has a cycle, or a delta does not fit its base.
    """
    return _load(defaults if path is None else Path(path), (), defaults.resolve())


def select(config: dict, sections: Iterable[str]) -> dict:
    """Return the tables of a config named by dotted paths.

    The tables are nested as they are in the config:
    `select(config, ["chamfer", "stages.root"])` is
    `{"chamfer": {...}, "stages": {"root": {...}}}`, what one stage reads and nothing
    else.

    Args:
        config: The resolved configuration.
        sections: Dotted paths of the tables.

    Returns:
        The selected tables.
    """
    selected: dict = {}
    for section in sections:
        *parents, last = section.split(".")
        source, target = config, selected
        for name in parents:
            source, target = source[name], target.setdefault(name, {})
        target[last] = source[last]
    return selected


def _load(path: Path, chain: tuple[Path, ...], defaults: Path) -> dict:
    path = path.resolve()
    if path in chain:
        raise ConfigError(
            "config base cycle: " + " -> ".join(str(p) for p in (*chain, path))
        )

    try:
        with path.open("rb") as file:
            tables = tomllib.load(file)
    except FileNotFoundError:
        raise ConfigError(f"no such config file: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path}: {error}") from error

    # The defaults end the chain; every other file is a delta on its base.
    base = tables.pop("base", None)
    if path == defaults:
        return tables
    if not isinstance(base, str):
        raise ConfigError(
            f"{path} names no base; a delta starts with "
            f'base = "{defaults.relative_to(REPO_ROOT)}"'
        )
    return _merge(_load(REPO_ROOT / base, (*chain, path), defaults), tables, path, ())


def _merge(base: dict, delta: dict, source: Path, table: tuple[str, ...]) -> dict:
    """Lay `delta` over `base`: tables merge by key, other values replace."""
    merged = dict(base)
    for key, value in delta.items():
        name = ".".join((*table, key))

        # A weights table may add a key, as long as its value is a number.
        if table[-1:] == ("weights",):
            if not _same_type(0.0, value):
                raise ConfigError(
                    f"{source}: {name} is {_kind(value)}, a weight is a number"
                )
            merged[key] = value

        # Any other key must be the base's, with a value of the base's type.
        elif key not in base:
            near = difflib.get_close_matches(key, base, n=1)
            hint = f"; the nearest is {'.'.join((*table, near[0]))}" if near else ""
            raise ConfigError(
                f"{source}: the base has no "
                f"{'table' if isinstance(value, dict) else 'key'} {name}{hint}"
            )
        elif not _same_type(base[key], value):
            raise ConfigError(
                f"{source}: {name} is {_kind(value)}, the base has {_kind(base[key])}"
            )

        # A table merges key by key, and any other value replaces whole.
        else:
            merged[key] = (
                _merge(base[key], value, source, (*table, key))
                if isinstance(value, dict)
                else value
            )
    return merged


def _same_type(base: object, value: object) -> bool:
    """Return whether `value` has the type of the base value.

    An integer may stand where the base has a float.
    """
    if isinstance(base, float):
        return isinstance(value, int | float) and not isinstance(value, bool)
    return type(value) is type(base)


def _kind(value: object) -> str:
    return "a table" if isinstance(value, dict) else type(value).__name__
