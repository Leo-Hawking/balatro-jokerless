"""L1：Rust 随机数与 LuaJIT 里的原版函数逐次比较。"""

import math
import random
import subprocess
from pathlib import Path

import pytest
from balatro_rl import Streams

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "vendor" / "balatro_src"
SEEDS, ROUNDS = 5_000, 50  # 每轮 4 次调用，共 100 万次


def same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


@pytest.mark.skipif(not SRC.exists(), reason="vendor/ 里没有原版源码")
def test_matches_original():
    rng = random.Random(0)
    alphabet = "123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"
    seeds = ["XEQH7CP9"]  # 哈希退化成 NaN 的种子
    seeds += ["".join(rng.choices(alphabet, k=8)) for _ in range(SEEDS - 1)]
    out = subprocess.run(
        [ROOT / "oracle/luajit", ROOT / "oracle/rng_dump.lua", SRC, str(ROUNDS)],
        input="\n".join(seeds) + "\n", capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    assert len(out) == SEEDS * ROUNDS

    lines = iter(out)
    for seed in seeds:
        s = Streams(seed)
        for n in range(ROUNDS):
            value, roll, pick, cards = next(lines).split()
            where = f"种子 {seed} 第 {n + 1} 轮"
            assert same(s.seed("cdt1"), float(value)), where
            assert s.roll("lucky_mult") == float(roll), where
            assert s.pick("erratic", 52) == int(pick), where
            assert ",".join(map(str, s.shuffled("nr1", 52))) == cards, where
