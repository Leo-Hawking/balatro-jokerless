"""第二底注 Boss 的限制要了多少命，出牌网络学会应付了没有，还差多少。

    python -m training.studies.bosses J-Ws2s11long-s21-practice …      # 每个策略约 1 分半

对每个联合训练的策略，先用它自己打新局，把走到第二底注 Boss 门口的局面存下来，然后在同一批门口、同一批未来上比较：

- 同一个局面依次换上 18 种 Boss，分别由训练前的出牌网络、训练后的出牌网络来打，差值就是学会的应付办法；
- 换成对得分没有影响的 The Tooth（目标同为 1,600）再打，差值就是限制本身的代价；
- 先往前推演再出牌：概率最高的 12 个动作各试 24 个重抽的未来，选赢得最多的。差值就是出牌还能改进多少的下限。
"""

import json
import sys

import numpy as np
import torch
from balatro_rl import Env

from ..ante_two import DATA
from ..encoding import encode, features
from ..evaluate import greedy
from ..joint import BOSSES
from ..replay import network, store
from ..runner import Game, entry_name, play_all
from ..shopnet import choices, encode_visits
from ..splits import PROBE, dev_branch

PLAIN = "bl_tooth"  # 每出一张牌扣 1 元，不影响得分


def doors(roots, choose, build=None, shop=None):
    """打新局，返回走到第二底注 Boss 门口的局面。"""
    found = []

    def watch(game, obs):
        if entry_name(obs) == "Boss2":
            found.append(game.env.clone())

    for _ in play_all([Game(Env(r), build, watch) for r in roots], choose, "ante2", shop):
        pass
    return found


def fights(envs, bosses, shift=0):
    """每个门口局面换上指定的 Boss（None 是原来的），重抽未来后开打。"""
    games = []
    for i, (env, boss) in enumerate(zip(envs, bosses)):
        env = env.clone()
        if boss:
            env.set_boss(boss)
        env.resample_hidden(dev_branch(shift + i))
        games.append(Game(env, None))
    return games


def beat(games, choose):
    """打完这些 Boss 战，返回每场是否打过。"""
    won = np.zeros(len(games), bool)
    for i, *_, cleared in play_all(games, choose, "ante2"):
        won[i] |= cleared
    return won


@torch.no_grad()
def ahead(net, top=12, futures=24, block=40):
    """往前推演一步再出牌。推演只用公开信息：看不见的牌每次重抽。"""
    tries = 0

    def choose(games):
        nonlocal tries
        kinds, subs = [], []
        for start in range(0, len(games), block):
            part = games[start : start + block]
            joint = net(features(encode([g.obs for g in part]))).joint()
            logp, act = joint.topk(top)
            trials, owner = [], []
            for i, (g, ps, xs) in enumerate(zip(part, logp.tolist(), act.tolist())):
                for j, (p, a) in enumerate(zip(ps, xs)):
                    for f in range(futures if p > -50 else 0):
                        env = g.env.clone()
                        env.resample_hidden((1 << 50) + tries + f)  # 同一局面的各个动作用同一批未来
                        trial = Game(env, None)
                        owner.append((i, j, trial.play("ante2", a // 218, a % 218)[0]))
                        trials.append(trial)
                tries += futures
            done = beat(trials, greedy(net, size=4096))
            score = np.full((len(part), top), -1.0)
            for (i, j, now), later in zip(owner, done):
                score[i, j] = max(score[i, j], 0) + (now or later)
            best = score.argmax(1)  # 并列时取概率高的
            for row, j in zip(act.tolist(), best):
                kinds.append(row[j] // 218)
                subs.append(row[j] % 218)
        return kinds, subs

    return choose


def searched(games, net, **options):
    """用推演打完这些 Boss 战。"""
    choose, won, live = ahead(net, **options), np.zeros(len(games), bool), list(range(len(games)))
    while live:
        for i, k, s in zip(live, *choose([games[i] for i in live])):
            won[i] = games[i].play("ante2", k, s)[0] > 0
        live = [i for i in live if games[i].obs]
    return won


@torch.no_grad()
def shopping_by_boss(name, roots=512):
    """同一个商店局面依次换上 18 种 Boss，看商店网络的选择变不变。只看第二底注的两家店，那时 Boss 已经亮出来。

    返回 局面 × Boss × 动作类别（买星球、开包、刷新、离店）的概率，以及每个局面是哪家店。
    """
    seen, shop, net = [], store(name), store(name, raw=True)

    def look(obs, envs):
        seen.extend((e.clone(), entry_name(o)) for o, e in zip(obs, envs) if o["phase"] == "shop" and entry_name(o) in ("Big2", "Boss2"))
        return shop(obs, envs)

    for _ in play_all([Game(Env(r), None) for r in PROBE[:roots]], greedy(network(name)), "ante2", look):
        pass
    kinds, out = ("buy_and_use", "open_pack", "reroll", "leave_shop"), np.zeros((len(seen), len(BOSSES), 4), np.float32)
    for j, boss in enumerate(BOSSES):
        for env, _ in seen:
            env.set_boss(boss)
        obs = [env.observe() for env, _ in seen]
        slots = [choices(o, env) for o, (env, _) in zip(obs, seen)]
        for i, (row, p) in enumerate(zip(slots, net(encode_visits(obs, slots)).logp.exp().tolist())):
            for a, x in zip(row, p):
                if a:
                    out[i, j, kinds.index(a[0])] += x
    return out, np.array([place for _, place in seen])


def measure(name, others, roots=512, deep=12):
    """联合训练的策略 name 走到的门口局面上，others 里的出牌网络（旧的、另一组训练的）和它自己各打一遍。

    返回 {出牌网络: 局面 × (18 种 Boss + 没有限制)}，“推演”只打前 deep 个局面。
    """
    net = network(name)
    envs = doors(PROBE[:roots], greedy(net), None, store(name))
    grid = lambda few: list(zip(*((e, b) for e in envs[:few] for b in (*BOSSES, PLAIN))))
    out = {label: beat(fights(*grid(None)), greedy(n)).reshape(len(envs), -1) for label, n in [*((k, network(o)) for k, o in others.items()), ("new", net)]}
    if deep:
        out["ahead"] = searched(fights(*grid(deep)), net).reshape(-1, len(BOSSES) + 1)
    out["buys"], out["place"] = shopping_by_boss(name)
    return out


def main():
    for name in sys.argv[1:]:
        start = json.loads((DATA / name / "config.json").read_text())["start"]
        r = measure(name, {"old": start})
        rate = lambda k, few=None: f"{r[k][:few, :-1].mean():.1%}"
        deep = len(r["ahead"])
        print(f"{name}：{len(r['new'])} 个门口局面 × {len(BOSSES)} 种 Boss | 训练前的出牌 {rate('old')} 训练后 {rate('new')} 没有限制 {r['new'][:, -1].mean():.1%}"
              f" | 前 {deep} 个局面：训练后 {rate('new', deep)} 推演 {rate('ahead')}")  # fmt: skip
        for j in r["new"].mean(0)[:-1].argsort():
            print(f"  {BOSSES[j][3:]:<9} 训练前 {r['old'][:, j].mean():>4.0%}  训练后 {r['new'][:, j].mean():>4.0%}")


if __name__ == "__main__":
    main()
