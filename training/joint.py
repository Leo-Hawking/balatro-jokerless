"""出牌和商店一起训练：每局从第一底注开始，打到第二底注的 Boss，两个网络同时更新，都不冻结。

    python -m training.joint --start A2-Ws8-s2-bigsaved --seed 30 --updates 40 --tag mine   # 约 4 分钟
    python -m training.joint --practice 0 --games 900 --tag nopractice …                    # 不做 Boss 练习

每次更新打完一批完整对局：
- 新局 games 局，全部决策由两个网络自己做，出牌一方和商店一方的样本都从这里来。
- Boss 练习 practice 场：从训练中自己走到第二底注 Boss 门口的局面里抽一个，换一个 Boss 再打，只产生出牌样本。
  胜负越难料的 Boss 抽得越多（权重 p(1-p)+0.02，p 是近期通过率），因为稳赢和必输的战斗学不到东西。
两方奖励相同：打过第二底注的 Boss 得 1，其余都是 0。存钱、买东西、刷新本身都不给分。
"""

import argparse
import json
from collections import Counter, deque
from dataclasses import asdict, dataclass, fields
from types import SimpleNamespace

import numpy as np
import torch
from balatro_rl import Env

from . import splits
from .ante_one import code_version
from .ante_two import DATA, snapshot
from .encoding import BOSS_ANTE, DEVICE, encode, features
from .evaluate import greedy, run, summary2
from .models import PlayNet, adopt
from .ppo import clock, ratio_error, update
from .runner import Game, entry_name
from .shopnet import ShopNet, choices, encode_visits, shopping

BOSSES = [b for b, ante in BOSS_ANTE.items() if ante <= 2]  # 第二底注会遇到的 18 种


@dataclass(frozen=True)
class Config:
    start: str = "A2-Ws7warm50k-s14-long"  # 出牌网络从哪次训练的最终策略接着练；商店网络总是从头学
    seed: int = 21
    tag: str = ""
    dev: str = "main"  # 最后一次评估用的清单：main 4,096 局，pilot 2,048 局。中途都用 pilot
    updates: int = 100
    check: int = 10  # 每隔几次更新评估一次
    games: int = 600  # 每次更新的新局数
    practice: int = 1200  # 每次更新的 Boss 练习场数
    lr: float = 3e-3
    epochs: int = 2
    minibatch: int = 1024
    shop_lr: float = 3e-3
    shop_epochs: int = 4
    shop_minibatch: int = 512
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad: float = 0.5
    lam: float = 0.95

    @property
    def name(self):
        short = self.start.removeprefix("A2-").replace("-", "")
        return "-".join(x for x in ("J", short, f"s{self.seed}", self.tag) if x)


def credit(who, value, outcome, lam):
    """每一方只看自己的决策：同一局里相邻两次本方决策首尾相接，最后一次拿到整局结果。返回优势（γ=1）。

    who[t] 是第 t 个时刻做决策的局号；value 按同样的顺序排成一列；outcome 是每局的结果。
    """
    after, acc = np.array(outcome, np.float32), np.zeros(len(outcome), np.float32)
    adv, end = np.empty(len(value), np.float32), len(value)
    for games in reversed(who):
        rows = slice(end - len(games), end)
        end -= len(games)
        acc[games] = after[games] - value[rows] + lam * acc[games]
        adv[rows], after[games] = acc[games], value[rows]
    return adv


class Track:
    """一方的样本，按时间顺序追加。特征占显存最多，预留一整块反复用。"""

    def __init__(self, room):
        self.room, self.store = room, None
        self.clear()

    def clear(self):
        self.n, self.who, self.rows = 0, [], []

    def add(self, x, out, who, free):
        joint = out.joint()
        act = torch.multinomial(joint.exp(), 1)[:, 0]
        end = self.n + len(who)
        if self.store is None or end > self.room:
            self.room = max(self.room, int(end * 1.3))
            old, self.store = self.store, type(x)(*(f.new_empty((self.room, *f.shape[1:])) for f in x))
            for whole, part in zip(self.store, old or ()):
                whole[: self.n] = part[: self.n]
        for whole, part in zip(self.store, x):
            whole[self.n : end] = part
        self.n = end
        self.who.append(np.array(who))
        self.rows.append((act, joint.gather(1, act[:, None])[:, 0], out.value, free))
        return act

    def batch(self, outcome, lam):
        act, logp, value, free = (torch.cat(c) for c in zip(*self.rows))
        adv = torch.from_numpy(credit(self.who, value.cpu().numpy(), outcome, lam)).to(DEVICE)
        x = type(self.store)(*(f[: self.n] for f in self.store))
        return {"x": x, "act": act, "logp": logp, "adv": adv, "ret": adv + value, "value": value, "free": free}


@torch.no_grad()
def rollout(play, shop, games, plays, visits):
    """把一批对局完整打完，两个网络都按概率抽样。样本追加到 plays、visits，返回每局结果。"""
    plays.clear(), visits.clear()
    outcome = np.zeros(len(games), np.float32)
    live = [i for i, g in enumerate(games) if g.obs]
    while live:
        shops = [i for i in live if games[i].obs["phase"] != "hand"]
        hands = [i for i in live if games[i].obs["phase"] == "hand"]
        if shops:
            obs = [games[i].obs for i in shops]
            slots = [choices(o, games[i].env) for i, o in zip(shops, obs)]
            x = encode_visits(obs, slots)
            act = visits.add(x, shop(x), shops, (x.valid.sum(1) > 1).float())
            for i, row, a in zip(shops, slots, act.tolist()):
                games[i].shop(row[a])
        if hands:
            x = features(encode([games[i].obs for i in hands]))
            act = plays.add(x, play(x), hands, torch.ones(len(hands), device=DEVICE))
            for i, a in zip(hands, act.tolist()):
                outcome[i] += games[i].play("ante2", a // 218, a % 218)[0]
        live = [i for i in live if games[i].obs]
    return outcome


class Practice:
    """Boss 限制的练习场。"""

    def __init__(self, init, keep=3000):
        self.init, self.count, self.rng = init, 0, np.random.default_rng(init)
        self.doors = deque(maxlen=keep)  # 最近走到第二底注 Boss 门口的局面
        self.recent = {b: np.array([1.0, 2.0]) for b in BOSSES}  # 近期的 (胜, 场)

    def watch(self, game, obs):
        if entry_name(obs) == "Boss2":
            self.doors.append(game.env.clone())

    def launch(self, n):
        p = np.array([won / total for won, total in self.recent.values()])
        weight = p * (1 - p) + 0.02
        bosses, games = [BOSSES[i] for i in self.rng.choice(len(BOSSES), n, p=weight / weight.sum())], []
        for boss in bosses:
            env = self.doors[self.rng.integers(len(self.doors))].clone()
            env.set_boss(boss)
            env.resample_hidden(splits.branch_seed(self.init, self.count))
            self.count += 1
            games.append(Game(env, None))
        return bosses, games

    def learn(self, bosses, won):
        for r in self.recent.values():
            r *= 0.8
        for boss, w in zip(bosses, won):
            self.recent[boss] += (w, 1)


def train(cfg, out):
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    play, shop = adopt(PlayNet().to(DEVICE), snapshot(cfg.start)["net"]), ShopNet().to(DEVICE)
    sides = {"play": (play, cfg), "shop": (shop, SimpleNamespace(**{**asdict(cfg), "lr": cfg.shop_lr, "epochs": cfg.shop_epochs, "minibatch": cfg.shop_minibatch}))}
    opts = {k: torch.optim.Adam(net.parameters(), lr=c.lr, fused=DEVICE.type == "cuda") for k, (net, c) in sides.items()}
    plays, visits, gym, begin, paused = Track(30 * cfg.games + 6 * cfg.practice), Track(20 * cfg.games), Practice(cfg.seed), clock(), 0.0
    seen, launched = Counter(), 0

    def check(u, roots):
        nonlocal paused
        t = clock()
        r = run(roots, greedy(play), None, "ante2", shopping(shop))
        np.savez_compressed(out / f"roots_{u}.npz", **r)
        torch.save({"net": play.state_dict(), "shop": shop.state_dict(), "config": {**asdict(cfg), "width": 64, "draws": True}, "seen": u}, out / f"policy_{u}.pt")
        buys = r["shop"].mean(0)
        s = {"update": u, "decisions": dict(seen), "seconds": round(t - begin - paused, 1), "planet": buys[0], "pack": buys[1], "reroll": buys[2], **summary2(r)}
        with (out / "evals.jsonl").open("a") as f:
            f.write(json.dumps(s) + "\n")
        print(
            f"  {cfg.name} 更新 {u:>3} {s['seconds']:>5.0f} 秒，出牌 {seen['play'] / 1e6:.2f}M 商店 {seen['shop'] / 1e6:.2f}M | P1 {s['P1']:.1%} P2 {s['P2']:.1%}"
            f" [{s['P2_ci'][0]:.1%}, {s['P2_ci'][1]:.1%}] | 各盲 {' '.join(f'{b:.0%}' for b in s['blinds'])} | 每局买明牌 {buys[0]:.1f} 开包 {buys[1]:.1f} 刷新 {buys[2]:.1f}",
            flush=True,
        )
        paused += clock() - t

    check(0, splits.DEV_PILOT)
    for u in range(1, cfg.updates + 1):
        t = clock()
        games = [Game(Env(splits.train_root(cfg.seed, launched + i)), None, gym.watch) for i in range(cfg.games)]
        launched += cfg.games
        bosses, fights = gym.launch(cfg.practice) if cfg.practice and gym.doors else ([], [])
        won = rollout(play, shop, games + fights, plays, visits)
        gym.learn(bosses, won[cfg.games :])
        batch = {"play": plays.batch(won, cfg.lam), "shop": visits.batch(won, cfg.lam)}
        if u == 1:  # 按采样时的分批重算，概率比应该是 1
            worst = max(ratio_error(sides[k][0], batch[k], [len(w) for w in track.who]) for k, track in (("play", plays), ("shop", visits)))
            assert worst < 1e-5, f"更新前概率比偏离 1 达 {worst:.1e}"
        t_update, row = clock(), {"update": u, "won": float(won[: cfg.games].mean()), "launched": launched}
        for k, (net, c) in sides.items():
            opts[k].param_groups[0]["lr"] = c.lr * (1 - (u - 1) / cfg.updates)  # 线性降到 0
            row[k] = {"rows": len(batch[k]["act"]), "free": int(batch[k]["free"].sum()), **update(net, opts[k], batch[k], c)}
            seen[k] += row[k]["free"]
        row |= {"practice": {b: [float(w), n] for b in BOSSES if (n := bosses.count(b)) for w in [sum(x for x, y in zip(won[cfg.games :], bosses) if y == b)]}}
        row |= {"seconds": round(clock() - begin - paused, 1), "rollout": round(t_update - t, 2), "learn": round(clock() - t_update, 2)}
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if u == cfg.updates:
            check(u, splits.DEV if cfg.dev == "main" else splits.DEV_PILOT)
        elif u % cfg.check == 0:
            check(u, splits.DEV_PILOT)


def record(cfg, out):
    lines = lambda name: [json.loads(x) for x in (out / name).read_text().splitlines()]
    evals, rows, (commit, clean, digest) = lines("evals.jsonl"), lines("metrics.jsonl"), code_version()
    curve = "\n".join(
        f"| {e['update']} | {e['decisions'].get('play', 0):,} | {e['decisions'].get('shop', 0):,} | {e['n']:,} | {e['P1']:.1%} | **{e['P2']:.1%}** [{e['P2_ci'][0]:.1%}, {e['P2_ci'][1]:.1%}]"
        f" | {e['planet']:.1f} / {e['pack']:.1f} / {e['reroll']:.1f} |" for e in evals
    )  # fmt: skip
    (out / "run.md").write_text(f"""# {cfg.name}

- 两个网络一起训练。出牌起点 {cfg.start}，商店从头学。奖励只在打过第二底注 Boss 时给 1。
- 参数：{'、'.join(f'{k}={v}' for k, v in asdict(cfg).items())}
- 引擎提交 {commit}（engine、py/src、tables {'无改动' if clean else '有改动'}），training/*.py 的 sha256 前 12 位 {digest}
- 复现：`python -m training.joint {' '.join(f'--{f.name} {getattr(cfg, f.name)}' for f in fields(cfg) if f.name in ('start', 'seed') or getattr(cfg, f.name) != f.default)}`
- 训练 {rows[-1]['seconds']:.0f} 秒（不含评估），新局 {rows[-1]['launched']:,}，Boss 练习 {sum(n for r in rows for _, n in r['practice'].values()):,} 场。

| 更新次数 | 出牌决策 | 商店决策（有得选的） | 评估局数 | P1 | P2 与 95% 区间 | 每局买明牌 / 开包 / 刷新 |
|---:|---:|---:|---:|---:|---:|---:|
{curve}
""")  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Config):
        parser.add_argument(f"--{f.name}", type=f.type, default=f.default)
    cfg = Config(**vars(parser.parse_args()))
    out = DATA / cfg.name
    out.mkdir(parents=True)  # 已有同名结果就报错，不覆盖
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    train(cfg, out)
    record(cfg, out)


if __name__ == "__main__":
    main()
