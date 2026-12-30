"""Which openings are used for what.

Openings and redraws use the same fast random numbers, so no two ranges may overlap. Every range below 2,228,192 that is not listed here was played
during development and says nothing new about a player."""

EXAM = range(2_190_000, 2_198_192)  # every version plays these, so that two versions can be compared game by game
FRESH = range(2_220_000, 2_228_192)  # played once, by the final version and the one before it, to confirm the gain
SEALED = range(2_000_000, 2_065_536)  # never played so far

_BLOCK = 1 << 26


def train_root(run: int, i: int) -> int:
    """Opening of the i-th game of training run number `run`. A number that was used once must not be used again; 0 to 270 were used during development."""
    assert 0 <= i < _BLOCK
    return (1 << 32) + run * _BLOCK + i


def branch_seed(run: int, i: int) -> int:
    """Seed that redraws everything not yet seen when a game continues from the middle."""
    assert 0 <= i < _BLOCK
    return (1 << 48) + run * _BLOCK + i
