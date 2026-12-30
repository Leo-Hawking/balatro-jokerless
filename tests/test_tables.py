"""L0: tables/ agrees with the original and with the numbers in PLAN sections 7 and 8.2."""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "vendor" / "balatro_src"
GAME = Path(os.environ.get("BALATRO_DIR", "/mnt/d/SteamLibrary/steamapps/common/Balatro"))
needs_source = pytest.mark.skipif(not SRC.exists(), reason="the original source is missing in vendor/")


def load(name):
    return json.loads((ROOT / "tables" / f"{name}.json").read_text())


@needs_source
def test_tables_are_fresh(tmp_path):
    subprocess.run(
        [ROOT / "oracle/luajit", ROOT / "oracle/export_tables.lua", SRC, tmp_path], check=True
    )
    exported = {p.name: p.read_text() for p in tmp_path.glob("*.json")}
    committed = {p.name: p.read_text() for p in (ROOT / "tables").glob("*.json")}
    del committed["hand_pairs_order.json"]  # exported by the game's own DLL, see the next test
    assert exported == committed


@needs_source
@pytest.mark.skipif(not (GAME / "lua51.dll").exists(), reason="no lua51.dll in the game folder")
def test_hand_order_matches_game_dll(tmp_path):
    empty, out = tmp_path / "empty", tmp_path / "order.json"
    empty.touch()
    subprocess.run(
        [ROOT / "oracle/win/run.sh", ROOT / "oracle/win/hand_order.lua", empty, out], check=True
    )
    assert json.loads(out.read_text()) == load("hand_pairs_order")


def test_hand_order_is_complete():
    assert sorted(load("hand_pairs_order")) == sorted(h["key"] for h in load("hands"))


def test_pool_sizes():
    pools = load("pools")
    assert len(pools["tarot"]) == 21
    assert (len(pools["planet_start"]), len(pools["planet_all"])) == (9, 12)
    assert len(pools["spectral"]) == 15
    assert not {"c_soul", "c_black_hole", "c_wraith"} & set(pools["spectral"])
    assert (len(pools["voucher_start"]), len(pools["voucher_all"])) == (16, 31)
    assert [len(pools["tags"][str(a)]) for a in range(1, 9)] == [10] + [16] * 7
    assert [len(pools["bosses"][str(a)]) for a in range(1, 8)] == [8, 18, 20, 21, 22, 23, 23]
    assert pools["bosses"]["8"] == ["bl_final_bell", "bl_final_vessel"]
    assert not any("buffoon" in key for key in pools["booster"])


def test_orders_are_unique():
    """The original sorts by order before drawing, so equal values would make the order uncertain."""
    for name in ["tarots", "planets", "spectrals", "vouchers", "boosters", "enhancements", "tags"]:
        orders = [row["order"] for row in load(name)]
        assert len(orders) == len(set(orders)), name


def test_pack_odds():
    allowed = set(load("pools")["booster"])
    packs = [p for p in load("boosters") if p["key"] in allowed]
    total = sum(p["weight"] for p in packs)

    def share(kind, size=""):
        return sum(p["weight"] for p in packs if p["kind"] == kind and size in p["key"])

    for kind in ["Arcana", "Celestial", "Standard"]:
        assert share(kind) / total == pytest.approx(0.3175, abs=5e-5)
        sizes = [share(kind, s) / share(kind) for s in ["normal", "jumbo", "mega"]]
        assert sizes == pytest.approx([0.6154, 0.3077, 0.0769], abs=5e-5)
    assert share("Spectral") / total == pytest.approx(0.0474, abs=5e-5)
    sizes = [share("Spectral", s) / share("Spectral") for s in ["normal", "jumbo", "mega"]]
    assert sizes == pytest.approx([0.6186, 0.3093, 0.0722], abs=5e-5)


def test_voucher_values():
    extra = {v["key"]: v["config"].get("extra") for v in load("vouchers")}
    defaults = load("defaults")
    for key in ["v_grabber", "v_nacho_tong", "v_wasteful", "v_recyclomancy", "v_paint_brush",
                "v_palette", "v_hieroglyph", "v_petroglyph"]:
        assert extra[key] == 1, key
    assert extra["v_observatory"] == 1.5
    assert [extra[k] / 5 for k in ["v_seed_money", "v_money_tree"]] == [10, 20]
    assert [extra[k] for k in ["v_clearance_sale", "v_liquidation"]] == [25, 50]
    assert [extra[k] for k in ["v_reroll_surplus", "v_reroll_glut"]] == [2, 2]
    assert [extra[k] for k in ["v_hone", "v_glow_up"]] == [2, 4]
    assert extra["v_magic_trick"] == 4
    for kind in ["tarot", "planet"]:
        rate = defaults[f"{kind}_rate"]
        assert rate * extra[f"v_{kind}_merchant"] == pytest.approx(9.6)
        assert rate * extra[f"v_{kind}_tycoon"] == 32


def test_start():
    params, defaults = load("challenge")["starting_params"], load("defaults")
    names = ["hands", "discards", "hand_size", "dollars", "consumable_slots", "joker_slots", "reroll_cost"]
    assert [params[n] for n in names] == [4, 3, 8, 4, 2, 0, 5]
    assert len(load("cards")) == 52
    assert (defaults["interest_cap"] / 5, defaults["shop_slots"]) == (5, 2)
    blinds = {b["key"]: b for b in load("blinds")}
    assert defaults["blind_amounts"][8] * blinds["bl_final_vessel"]["mult"] == 300_000
