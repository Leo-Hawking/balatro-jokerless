"""M4: replays of whole runs are the same as the original. docs/VERSION.md has the command for the full million steps with the coverage table; this is a small batch."""

import pytest

from test_scoring import ROOT, compare

pytestmark = pytest.mark.skipif(not (ROOT / "vendor/balatro_src").exists(), reason="the original source is missing")


@pytest.mark.parametrize("speed, steps, seed", [(4096, 12000, 11), (4, 2500, 12)])
def test_replay(speed, steps, seed):
    out = compare("--replay", "--steps", str(steps), "--seed", str(seed), "--speed", str(speed), "--jobs", "12")
    assert ", 0 runs different" in out
