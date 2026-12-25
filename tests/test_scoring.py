"""M3：计分与原版零差异。对照程序在 diff/，有任何一手不一致就返回非零。"""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / "vendor/balatro_src").exists(), reason="没有原版源码")


def compare(*args):
    result = subprocess.run(
        ["cargo", "run", "--release", "--quiet", "-p", "balatro-diff", "--", *args],
        cwd=ROOT, capture_output=True, text=True,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout[-5000:] + result.stderr[-2000:]
    return result.stdout


def test_million_hands():
    """L2：直接调用原版计分函数，100 万手。"""
    out = compare("--hands", "1000000")
    assert "1000000 手，0 手不一致" in out
    assert "牌型：出现 12 / 12 种" in out
    assert "盲注：出现 30 / 30 种" in out
    assert "组合：出现 180 / 180 种" in out


def test_full_flow():
    """走完整的出牌流程，确认批量模式跳过动画没有改变结果。换一个种子，局面与上面不同。"""
    out = compare("--full", "--hands", "1500", "--seed", "2")
    assert "1500 手，0 手不一致" in out
    assert "盲注：出现 30 / 30 种" in out
