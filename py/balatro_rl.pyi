"""小丑牌「无小丑」挑战模拟器。用法和字段说明见 docs/API.md。"""

from typing import Any, Literal, Mapping, Sequence, TypedDict

type Card = tuple[str, int, str | None, str | None, str | None, bool, bool]
"""(花色, 点数 2–14, 强化, 版本, 蜡封, 本底注打出过, 失效)"""
type Targets = int | tuple[int, int] | None
"""手牌位掩码；Death 是 (被改的牌, 照抄的牌)；不用选牌时是 None"""
type Action = tuple[str] | tuple[str, int] | tuple[str, int, Targets]
type Event = tuple[Any, ...]

class StartState(TypedDict, total=False):
    deck: Sequence[tuple[Any, ...]]
    """每张牌写 Card 的前 2 到 5 项"""
    vouchers: Sequence[str]
    dollars: int
    levels: Mapping[str, int]
    consumables: Sequence[str]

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
        """整数种子用快速随机数；字符串是原版种子，结果和原版游戏逐步相同。"""
    def reset(self, seed: int | str, start_state: StartState | None = None, score_scale: float = 1.0) -> None: ...
    def legal_actions(self) -> list[Action]:
        """没结束的局面一定不为空。"""
    def step(self, action: Action) -> tuple[Literal[0, 1], bool, list[Event]]:
        """返回 (通关为 1 否则 0, 是否结束, 事件)。非法动作抛 ValueError，局面不变。"""
    def observe(self) -> dict[str, Any]: ...
    def clone(self) -> Env:
        """完整复制，包括看不见的部分和随机数。用来搜索时，先对副本调用 resample_hidden。"""
    def resample_hidden(self, seed: int | None = None) -> None:
        """重新抽取所有看不见的东西和以后的随机数；observe() 不变。不给种子时每次都不同。"""
    def set_boss(self, key: str) -> None:
        """换掉本底注的 Boss，见 BOSSES。"""

class Streams:
    """原版随机流，供对照测试使用。"""
    def __init__(self, seed: str) -> None: ...
    def seed(self, key: str) -> float: ...
    def roll(self, key: str) -> float: ...
    def pick(self, key: str, n: int) -> int: ...
    def shuffled(self, key: str, n: int) -> list[int]: ...
