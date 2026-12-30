"""Simulator for Balatro's Jokerless challenge. Usage and field reference: docs/API.md."""

from typing import Any, Literal, Mapping, Sequence, TypedDict

type Card = tuple[str, int, str | None, str | None, str | None, bool, bool]
"""(suit, rank 2-14, enhancement, edition, seal, played this Ante, debuffed)"""
type Targets = int | tuple[int, int] | None
"""Bit mask of hand positions; (card to change, card to copy) for Death; None when no targets are needed"""
type Action = tuple[str] | tuple[str, int] | tuple[str, int, Targets]
type Event = tuple[Any, ...]

class StartState(TypedDict, total=False):
    deck: Sequence[tuple[Any, ...]]
    """Each card is the first 2 to 5 items of Card"""
    vouchers: Sequence[str]
    dollars: int
    levels: Mapping[str, int]
    consumables: Sequence[str]
    ante: int
    """Start at the Small Blind of this Ante, 1 to 8"""

SUITS: tuple[str, ...]
EDITIONS: tuple[str, ...]
ENHANCEMENTS: tuple[str, ...]
SEALS: tuple[str, ...]
HANDS: tuple[str, ...]
CONSUMABLES: tuple[str, ...]
VOUCHERS: tuple[str, ...]
TAGS: tuple[str, ...]
PACKS: tuple[str, ...]
BOSSES: tuple[str, ...]

class Env:
    def __init__(self, seed: int | str, start_state: StartState | None = None, score_scale: float = 1.0) -> None:
        """An integer seed uses fast random numbers; a string is an original seed and matches the original game step by step."""
    def reset(self, seed: int | str, start_state: StartState | None = None, score_scale: float = 1.0) -> None: ...
    def legal_actions(self) -> list[Action]:
        """Never empty while the game is unfinished."""
    def step(self, action: Action) -> tuple[Literal[0, 1], bool, list[Event]]:
        """Return (1 for a win else 0, finished, events). An illegal action raises ValueError and changes nothing."""
    def observe(self) -> dict[str, Any]: ...
    def clone(self) -> Env:
        """Full copy, including hidden parts and random numbers. For search, call resample_hidden on the copy first."""
    def resample_hidden(self, seed: int | None = None) -> None:
        """Redraw everything hidden and all future random numbers; observe() stays the same. Without a seed, every call differs."""
    def set_boss(self, key: str) -> None:
        """Replace this Ante's Boss, see BOSSES."""

class Streams:
    """The original random streams, for comparison tests."""
    def __init__(self, seed: str) -> None: ...
    def seed(self, key: str) -> float: ...
    def roll(self, key: str) -> float: ...
    def pick(self, key: str, n: int) -> int: ...
    def shuffled(self, key: str, n: int) -> list[int]: ...
