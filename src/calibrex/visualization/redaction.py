"""Shortens file paths to their last part, for a report that is given to someone else."""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterable

_ABSOLUTE_PATH = (
    r"(?<![\w.|])(?:"
    r"(?:[A-Za-z]:[\\/]|\\\\|//)"
    r"(?:(?:[^\r\n'\"<>:|?*\\/]*[^\s'\"<>:|?*\\/])?[\\/])*[^\s'\"<>\\/]+"
    r"|/(?:[^\s'\"<>/]+/)*[^\s'\"<>/]+)"
)


class PathRedactor:
    """Replaces the paths in a text by ``.../`` and their last part.

    Absolute paths are found by their form. ``paths`` are the ones the artifact is known to
    name (the bag, the tf files, the arguments of the command): these are also found when they
    are relative or hold spaces. ``keep`` are names that only look like paths: ROS topics.
    """

    def __init__(
        self, *, enabled: bool = True, paths: Iterable[str] = (), keep: Iterable[str] = ()
    ) -> None:
        self.enabled = enabled
        self._keep = frozenset(keep)
        known: set[str] = set()
        for path in paths:
            bare = path.rstrip("\\/")
            if bare not in self._keep and ("/" in bare or "\\" in bare):
                known.add(bare)
                if "'" in bare:  # a command to copy writes it differently
                    known.add(shlex.quote(bare))
        inside = ""
        if known:
            listed = "|".join(re.escape(path) for path in sorted(known, key=lambda p: (-len(p), p)))
            # a relative one may be written out in full; what follows is a file of that directory
            before, after = r"(?:[^\s'\"<>=]*[\\/])?", r"(?:[\\/][^\s'\"<>\\/]+)*[\\/]?"
            inside = f"{before}(?:{listed}){after}|"
        self._pattern = re.compile(inside + _ABSOLUTE_PATH)

    def __call__(self, text: str) -> str:
        if not self.enabled:
            return text
        return self._pattern.sub(self._shorten, text)

    def _shorten(self, match: re.Match[str]) -> str:
        found = match.group(0)
        name = found.rstrip(".,:;)")
        if name in self._keep:
            return found
        return ".../" + found.replace("\\", "/").strip("'").rstrip("/").rsplit("/", 1)[-1]


def argument_paths(command: Iterable[str]) -> list[str]:
    """The arguments of a command that may be paths, also those in ``NAME=FILE``."""

    return [part for item in command for part in item.split("=")]
