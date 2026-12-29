"""跳过盲注拿标签值多少。训练里一直是每个盲注都打，这里量一下放开以后有没有好处。

    python -m training.studies.skips T8-T861-s71-gift                       # 同一个选盲局面，打和跳各走一次，每种标签 400 个局面
    python -m training.studies.skips T8-T861-s71-gift --rule 投资 流星 --games 2048   # 一见到这些标签就跳，打普通开局，看整局差多少

两条路后面都由同一个策略自己打，之后不再跳。策略没有为跳过练过，所以是保守的估计。
空灵标签送的幻灵包、优惠券标签多摆的优惠券现在都还不会用，这两行只是跳过的代价。杂耍标签会让手牌多到 11 张，网络装不下，不量。
没有显卡也能跑，慢几倍。
"""

import argparse
import sys

import numpy as np
from balatro_rl import TAGS, Env

from ..encoding import DEVICE, SLOTS
from ..replay import policy, store
from ..runner import Game, play_all
from ..splits import dev_branch
from ..text import table
from .full_evidence import gain
from .tarot_evidence import block

NAMES = {
    "tag_investment": "投资", "tag_voucher": "优惠券", "tag_boss": "Boss", "tag_standard": "标准", "tag_charm": "吊饰", "tag_meteor": "流星",
    "tag_handy": "顺手", "tag_garbage": "垃圾", "tag_ethereal": "空灵", "tag_coupon": "代金券", "tag_double": "双倍", "tag_juggle": "杂耍",
    "tag_d_six": "D6", "tag_skip": "速度", "tag_orbital": "轨道", "tag_economy": "经济",
}  # fmt: skip
assert set(NAMES) == set(TAGS)
KEEP = 400  # 每种标签留多少个局面


def buying(run):
    """商店策略。幻灵包它没学过，一律不要。"""
    own = store(run)

    def shop(obs, envs):
        out, know = [("skip_pack",)] * len(obs), [i for i, o in enumerate(obs) if o["phase"] != "spectral_pack"]
        for i, a in zip(know, own([obs[i] for i in know], [envs[i] for i in know]) if know else ()):
            out[i] = a
        return out

    return shop


def finish(games, choose, shop):
    """打完，返回每局打过几个盲注（跳过的不算，后面打过了就按后面的算）。"""
    stage, size = np.zeros(len(games), int), 1024 if DEVICE.type == "cuda" else 128  # 没有显卡时一次少打几局，省内存
    for at in range(0, len(games), size):
        for i, before, _, _, cleared in play_all(games[at : at + size], choose, "ante8", shop):
            if cleared:
                stage[at + i] = 3 * (before["ante"] - 1) + SLOTS[before["next_blind"]] + 1
        print(f"\r打完 {min(at + size, len(games)):,} / {len(games):,} 局", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return stage


def forks(run, games, keep=KEEP):
    """打一批普通开局，按标签留下遇到的选盲局面，每种最多 keep 个。返回 [(标签, 底注, 环境副本)]。"""
    seen = {t: [] for t in TAGS}

    def watch(game, obs):
        tag = None if obs["next_blind"] == "Boss" else obs["skip_tags"][SLOTS[obs["next_blind"]]]
        if tag not in (None, "tag_juggle"):
            seen[tag].append((tag, obs["ante"], game.env.clone()))

    finish([Game(Env(r), None, watch) for r in block(run, games)], policy(run), buying(run))
    rng = np.random.default_rng(0)
    return [found[i] for found in seen.values() for i in rng.permutation(len(found))[:keep]]


def both(run, states):
    """每个局面打和跳各走一次，两边后面的运气用同一个种子重抽。返回两列打过的盲注数。"""
    games = []
    for action in ("play_blind", "skip_blind"):
        for i, (_, _, env) in enumerate(states):
            e = env.clone()
            e.resample_hidden(dev_branch(3_000_000 + i))
            e.step((action,))
            games.append(Game(e, None))
    before = np.array([3 * (ante - 1) for _, ante, _ in states] * 2)
    return np.maximum(finish(games, policy(run), buying(run)), before).reshape(2, -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--games", type=int, default=2048)
    parser.add_argument("--keep", type=int, default=KEEP)
    parser.add_argument("--rule", nargs="*", help="见到这些标签就跳，打普通开局")
    args = parser.parse_args()
    show = lambda d, e: f"{d:+.2f} ±{1.96 * e:.2f}"
    if args.rule:
        tags = {t for t, name in NAMES.items() if name in args.rule and name != "杂耍"}
        assert len(tags) == len(args.rule), f"标签名字只能是：{'、'.join(NAMES.values())}"
        count = []

        def skip(obs):
            count.append(obs["skip_tags"][SLOTS[obs["next_blind"]]] in tags)
            return count[-1]

        roots, choose, shop = block(args.run, args.games), policy(args.run), buying(args.run)
        base, new = (finish([Game(Env(r), None, skip=s) for r in roots], choose, shop) for s in (None, skip))
        print(f"从不跳：平均过 {(base // 3).mean():.3f} 个底注，打过第八底注 {(base == 24).mean():.2%}")
        print(f"见到就跳：{(new // 3).mean():.3f}，{(new == 24).mean():.2%}，差 {show(*gain(new, base))}，平均每局跳 {sum(count) / len(roots):.1f} 次")
        return
    states = forks(args.run, args.games, args.keep)
    play, skip = both(args.run, states)
    tag, ante, rows = np.array([s[0] for s in states]), np.array([s[1] for s in states]), []
    for t in set(tag):
        on = [tag == t, (tag == t) & (ante <= 2), (tag == t) & (ante > 2)]
        rows.append((gain(skip[on[0]], play[on[0]])[0], [NAMES[t], f"{on[0].sum()}", *(show(*gain(skip[o], play[o])) if o.sum() > 30 else "" for o in on)]))
    print("\n".join(table([f"{args.run}：跳过拿什么标签", "几个局面", "比打这个盲注平均多过几个底注", "在前两个底注跳", "第三底注以后跳"], [r for _, r in sorted(rows, key=lambda x: -x[0])])))


if __name__ == "__main__":
    main()
