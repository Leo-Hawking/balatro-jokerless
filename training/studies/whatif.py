"""网络分得清底注吗：同一个局面，只把“第几底注”和对应的目标分换掉，看选择变多少。

    python -m training.studies.whatif T8-T43-s51-line2

牌组、钱、等级、货架、手牌都不动，所以选择的差别只能来自网络对底注的认识。商店和出牌分开看。
结果也存进这次训练自己的目录（whatif.json），报告会用到。
"""

import argparse
import json

import torch
from balatro_rl import HANDS, Env

from ..ante_two import DATA
from ..encoding import N_SUB, encode, features
from ..replay import goods, network, policy, store
from ..runner import PLANET_HAND, Game, play_all
from ..shopnet import PACKS, SPECTRAL, STANDARD, encode_visits, visit
from ..tarot import look
from ..text import table
from .tarot_evidence import block

ANTES = range(1, 9)
SHOP = ("买星球牌、开天体包", "买塔罗牌、开塔罗包", "刷新", "离店", "用掉或卖掉手里的牌", "开标准包、幻灵包")
PLAY = ("出牌", "弃牌", "用塔罗牌")


def amounts():
    """各底注的基础目标分，直接问引擎：拿牌型等级极高的一局走到底。"""
    game, out = Game(Env(0, {"levels": {h: 500 for h in HANDS}})), {}
    while game.obs:
        out[game.obs["ante"]] = game.obs["targets"][0]
        game.play("ante8", 0, int(features(encode([game.obs])).score[0].argmax()))
    assert list(out) == list(ANTES)
    return out


def moved(obs, ante, base):
    """同一个局面搬到第 ante 底注：目标分和已得的分按比例换，其余都不动。"""
    ratio = base[ante] / base[obs["ante"]]
    out = {**obs, "ante": ante, "targets": [t * ratio for t in obs["targets"]]}
    return out | ({"target": obs["target"] * ratio, "chips": obs["chips"] * ratio} if obs["phase"] == "hand" else {})


def kind_of(obs, action):
    """商店里的一个选项属于 SHOP 的哪一类。"""
    if action[0] in ("use", "sell"):
        return 4
    if action[0] in ("reroll", "leave_shop"):
        return 2 + (action[0] == "leave_shop")
    item = obs["shop_packs"][action[1]][0] if action[0] == "open_pack" else obs["shop"][action[1]][0]
    return 5 if item in STANDARD or item in SPECTRAL else int(not (item in PLANET_HAND or item in PACKS))


def sample(run, games=400):
    """自己打一批局，留下第 2 到第 4 底注的商店局面和出牌局面。"""
    hands, shops, choose, buy = [], [], policy(run), store(run)

    def play(obs):
        hands.extend(o for o in obs if 2 <= o["ante"] <= 4)
        return choose(obs)

    def shop(obs, envs):
        shops.extend((o, e.clone()) for o, e in zip(obs, envs) if 2 <= o["ante"] <= 4 and o["phase"] == "shop")
        return buy(obs, envs)

    for _ in play_all([Game(Env(r), None) for r in block(run, games)], play, "ante8", shop):
        pass
    return hands, shops


@torch.no_grad()
def compare(run, hands, shops):
    """每个局面搬到 8 个底注各问一遍。返回 (商店各类的概率, 出牌各类的概率, 和原来的选择差多少)，都是 8 个底注的平均。"""
    base, play, shop = amounts(), network(run), store(run, raw=True)
    slots, _ = visit(play, [o for o, _ in shops], [e for _, e in shops], goods(run))
    kinds = torch.tensor([[kind_of(o, a) if a else 0 for a in row] for (o, _), row in zip(shops, slots)], device=play.sub.weight.device)
    ask_shop = lambda obs: shop(encode_visits(obs, slots)).logp.exp()
    ask_play = lambda obs: torch.cat([play(look(encode(obs[i : i + 1000]))).joint().exp() for i in range(0, len(obs), 1000)])
    spent = lambda p: torch.zeros(len(p), len(SHOP), device=p.device).scatter_add_(1, kinds, p).mean(0).tolist()
    split = lambda p: [p[:, :N_SUB].sum(1).mean().item(), p[:, N_SUB : 2 * N_SUB].sum(1).mean().item(), p[:, 2 * N_SUB :].sum(1).mean().item()]
    now_shop, now_play = ask_shop([o for o, _ in shops]), ask_play(hands)
    out = {"shop": [], "play": [], "gap": []}
    for a in ANTES:
        p, q = ask_shop([moved(o, a, base) for o, _ in shops]), ask_play([moved(o, a, base) for o in hands])
        out["shop"].append(spent(p))
        out["play"].append(split(q))
        out["gap"].append([(p - now_shop).abs().sum(1).mean().item() / 2, (q - now_play).abs().sum(1).mean().item() / 2])
    return out | {"shops": len(shops), "hands": len(hands)}


def tell(out):
    cols = lambda rows, k: [f"{r[k]:.0%}" for r in rows]
    head = ["", *(f"当成第 {a} 底注" for a in ANTES)]
    return [
        f"{out['shops']:,} 个商店局面、{out['hands']:,} 个出牌局面，都来自自己打到的第 2 到第 4 底注", "",
        *table(head, [
            *([f"商店：{name}", *cols(out["shop"], k)] for k, name in enumerate(SHOP)),
            ["商店：选择和原来不同的比例", *cols(out["gap"], 0)],
            *([f"战斗：{name}", *cols(out["play"], k)] for k, name in enumerate(PLAY)),
            ["战斗：选择和原来不同的比例", *cols(out["gap"], 1)],
        ]),
    ]  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--games", type=int, default=400)
    args = parser.parse_args()
    out = compare(args.run, *sample(args.run, args.games))
    (DATA / args.run / "whatif.json").write_text(json.dumps(out))
    print("\n".join(tell(out)))


if __name__ == "__main__":
    main()
