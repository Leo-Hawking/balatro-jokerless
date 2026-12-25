"""M4：整局回放与原版零差异。完整的 100 万步和覆盖表见 docs/VERSION.md 里的命令，这里跑小批量。"""

import pytest

from test_scoring import ROOT, compare

pytestmark = pytest.mark.skipif(not (ROOT / "vendor/balatro_src").exists(), reason="没有原版源码")


@pytest.mark.parametrize("speed, steps, seed", [(4096, 12000, 11), (4, 2500, 12)])
def test_replay(speed, steps, seed):
    out = compare("--replay", "--steps", str(steps), "--seed", str(seed), "--speed", str(speed), "--jobs", "12")
    assert "，0 局不一致" in out
