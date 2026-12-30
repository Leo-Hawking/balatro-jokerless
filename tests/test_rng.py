"""L1: compares the Rust random numbers with the original functions, run both on Linux LuaJIT and on the game's own lua51.dll."""

import math
import os
import random
import subprocess
from pathlib import Path

import pytest
from balatro_jokerless import Streams

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "vendor" / "balatro_src"
GAME = Path(os.environ.get("BALATRO_DIR", "/mnt/d/SteamLibrary/steamapps/common/Balatro"))
SEEDS, ROUNDS = 5_000, 50  # 4 calls per round, 1 million in all


def same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def number(text: str) -> float:
    """Old versions of MSVC write NaN as 1.#QNAN or -1.#IND."""
    return math.nan if "#" in text else float(text)


@pytest.mark.skipif(not SRC.exists(), reason="the original source is missing in vendor/")
@pytest.mark.parametrize("runtime", ["linux", "game_dll"])
def test_matches_original(runtime, tmp_path):
    if runtime == "game_dll" and not (GAME / "lua51.dll").exists():
        pytest.skip("no lua51.dll in the game folder")
    rng = random.Random(0)
    alphabet = "123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"
    seeds = ["XEQH7CP9"]  # a seed whose hash degenerates to NaN
    seeds += ["".join(rng.choices(alphabet, k=8)) for _ in range(SEEDS - 1)]

    infile, outfile = tmp_path / "in.txt", tmp_path / "out.txt"
    infile.write_text("\n".join([str(ROUNDS), *seeds]) + "\n")
    script = ROOT / "oracle/rng_dump.lua"
    if runtime == "linux":
        cmd = [ROOT / "oracle/luajit", script, SRC, infile, outfile]
    else:
        cmd = [ROOT / "oracle/win/run.sh", script, infile, outfile]
    done = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    assert done.returncode == 0, done.stdout + done.stderr
    out = outfile.read_text().splitlines()
    assert len(out) == SEEDS * ROUNDS

    lines = iter(out)
    for seed in seeds:
        s = Streams(seed)
        for n in range(ROUNDS):
            value, roll, pick, cards = next(lines).split()
            where = f"seed {seed} round {n + 1}"
            assert same(s.seed("cdt1"), number(value)), where
            assert s.roll("lucky_mult") == number(roll), where
            assert s.pick("erratic", 52) == int(pick), where
            assert ",".join(map(str, s.shuffled("nr1", 52))) == cards, where
