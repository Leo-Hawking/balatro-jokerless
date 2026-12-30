"""M3: scoring is the same as in the original. The comparison program is in diff/ and returns an error if a single hand differs."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / "vendor/balatro_src").exists(), reason="the original source is missing")


def compare(*args):
    result = subprocess.run(
        ["cargo", "run", "--release", "--quiet", "-p", "balatro-diff", "--", *args],
        cwd=ROOT, capture_output=True, text=True,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout[-5000:] + result.stderr[-2000:]
    return result.stdout


def test_million_hands():
    """L2: calls the original scoring functions directly for 1 million hands."""
    out = compare("--hands", "1000000")
    assert "1000000 hands, 0 different" in out
    assert "hand type: 12 of 12 seen" in out
    assert "blind: 30 of 30 seen" in out
    assert "combination: 180 of 180 seen" in out


def test_full_flow():
    """Goes through the whole process of playing a hand, to confirm that skipping animations changes nothing. Another seed gives other hands than above."""
    out = compare("--full", "--hands", "1500", "--seed", "2")
    assert "1500 hands, 0 different" in out
    assert "blind: 30 of 30 seen" in out
