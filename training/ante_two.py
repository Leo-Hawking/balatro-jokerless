"""第二底注训练：出牌网络从学会第一底注的策略接着练，商店固定为按价值买星球（runner.by_value）。

    python -m training.ante_two --start W-s8 --seed 1                      # 约 2 分钟
    python -m training.ante_two --start W-s8 --seed 1 --envs 1000 --minibatch 1024 --tag big
    python -m training.ante_two --start W-s8 --seed 1 --saved true --tag saved

奖励只在打过第二底注的 Boss 时给 1。结果写进 data/training/A2-<编号>/，文件与第一底注相同。
"""

import argparse
import json
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch

from . import splits
from .ante_one import ROOT, code_version
from .encoding import DEVICE
from .evaluate import greedy, run, summary2
from .models import PlayNet, adopt
from .ppo import Games, clock, collect, ratio_error, update
from .runner import BUILDS, Launcher, build_anchors

DATA = ROOT / "data" / "training"
CYCLES = {False: ("new",), True: ("new", "Small2", "new", "Big2", "new", "Boss2")}  # 存档局占一半，三个盲注各六分之一


@dataclass(frozen=True)
class Config:
    start: str = "W-s8"  # 从哪次第一底注训练的最终策略接着练；none 是从头学
    seed: int = 1
    tag: str = ""
    dev: str = "main"  # main 是固定的 4,096 局；pilot 是调参用的 2,048 局
    decisions: int = 500_000
    check: int = 100_000  # 每隔多少决策在调参清单上测一次；最后一次用 dev 指定的清单
    saved: bool = False  # 一半的局从第二底注的存档开始
    build: str = "value"
    envs: int = 250
    steps: int = 25
    epochs: int = 2
    minibatch: int = 256
    lr: float = 3e-3  # 调参清单上 1e-3 偏慢，6e-3 没有更好
    anneal: bool = True  # 学习率线性降到 0
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad: float = 0.5
    lam: float = 0.95
    width: int = 64
    draws: bool = True

    @property
    def name(self):
        return "-".join(x for x in ("A2", self.start.replace("-", ""), f"s{self.seed}", self.tag) if x)


def snapshot(name):
    """某次训练的最终策略。第一底注写 W-s8 这种短名，第二底注（A2-）、联合训练（J-）、加塔罗牌（T-）写完整目录名。
    名字后面加 @60 就取第 60 次更新时的策略。"""
    name, _, at = name.partition("@")
    out = DATA / (name if name.startswith(("A2-", "J-", "T-", "T8-")) else f"E10.1b-{name}")
    last = out / f"policy_{at}.pt" if at else max(out.glob("policy_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    return torch.load(last, map_location=DEVICE)


def train(cfg, out):
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    net = PlayNet(cfg.width).to(DEVICE)
    if cfg.start != "none":
        adopt(net, snapshot(cfg.start)["net"])
        net.reset_value()  # 价值的含义从“过第一底注”变成“过第二底注”
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, fused=DEVICE.type == "cuda")
    size, build = cfg.envs * cfg.steps, BUILDS[cfg.build]
    assert cfg.decisions % size == 0 and cfg.check % size == 0, f"决策数要是 {size} 的倍数"

    begin, paused = clock(), 0.0
    anchors = build_anchors(splits.ANCHOR_ROOTS2, greedy(net), None, build, "ante2") if cfg.saved else []
    launch = Launcher(cfg.seed, anchors, build, CYCLES[cfg.saved])
    print(f"{cfg.name}：第二底注存档 {sum(a.slot.endswith('2') for a in anchors)} 个（{clock() - begin:.1f} 秒）", flush=True)

    def check(seen, roots):
        nonlocal paused
        t = clock()
        result = run(roots, greedy(net, cfg.draws), build, "ante2")
        np.savez_compressed(out / f"roots_{seen}.npz", **result)
        torch.save({"net": net.state_dict(), "config": asdict(cfg), "seen": seen}, out / f"policy_{seen}.pt")
        s = {"seen": seen, "seconds": round(t - begin - paused, 2), **summary2(result)}
        with (out / "evals.jsonl").open("a") as f:
            f.write(json.dumps(s) + "\n")
        print(
            f"  {cfg.name} {seen:>9,} 决策 {s['seconds']:>5.0f} 秒 | P1 {s['P1']:.1%} P2 {s['P2']:.1%} [{s['P2_ci'][0]:.1%}, {s['P2_ci'][1]:.1%}]"
            f" | 各盲 {' '.join(f'{b:.0%}' for b in s['blinds'])} | 出 {s['plays']:.1f} 弃 {s['discards']:.1f}（{len(roots):,} 局）",
            flush=True,
        )
        paused += clock() - t

    check(0, splits.DEV_PILOT)
    games, ratio = Games(cfg.envs, launch, "ante2", cfg.saved), None
    for seen in range(size, cfg.decisions + 1, size):
        if cfg.anneal:
            opt.param_groups[0]["lr"] = cfg.lr * (1 - (seen - size) / cfg.decisions)
        t = clock()
        batch = collect(net, games, cfg.steps, cfg.lam, cfg.draws)
        if ratio is None:
            ratio = ratio_error(net, batch, cfg.envs)  # 分批和采样时一致，否则单精度舍入就有百万分之几的偏差
            assert ratio < 1e-5, f"更新前概率比偏离 1 达 {ratio:.1e}"
        t_update = clock()
        stats, mean_return = update(net, opt, batch, cfg), batch["ret"].mean().item()
        del batch  # 大批量占 1.2 GB 显存，不留到下一次采样
        ended, games.done = games.done, []
        row = {
            "seen": seen, "seconds": round(clock() - begin - paused, 2), "collect": round(t_update - t, 3), "update": round(clock() - t_update, 3),
            "won_ended": {e: [sum(ok for k, ok in ended if k == e), sum(k == e for k, _ in ended)] for e in launch.count},
            "antes": dict(games.antes), "return": mean_return, **stats,
        }  # fmt: skip
        games.antes.clear()
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if seen == cfg.decisions:
            check(seen, splits.DEV if cfg.dev == "main" else splits.DEV_PILOT)
        elif seen % cfg.check == 0:
            check(seen, splits.DEV_PILOT)
    return launch.count


def record(cfg, out, launched):
    lines = lambda name: [json.loads(x) for x in (out / name).read_text().splitlines()]
    evals, rows, (commit, clean, digest) = lines("evals.jsonl"), lines("metrics.jsonl"), code_version()
    in_two = sum(r["antes"].get("2", 0) for r in rows) / sum(sum(r["antes"].values()) for r in rows)
    curve = "\n".join(f"| {e['seen']:,} | {e['n']:,} | {e['P1']:.1%} | **{e['P2']:.1%}** [{e['P2_ci'][0]:.1%}, {e['P2_ci'][1]:.1%}] | {' / '.join(f'{b:.0%}' for b in e['blinds'])} |" for e in evals)
    bosses = "\n".join(f"| {b[3:]} | {k[0]} | {k[1] / max(k[0], 1):.0%} |" for b, k in evals[-1]["by_boss"].items())
    (out / "run.md").write_text(f"""# {cfg.name}

- 起点：{cfg.start} 的最终策略，重置价值头。商店规则 {cfg.build}。奖励只在打过第二底注 Boss 时给 1。
- 参数：{'、'.join(f'{k}={v}' for k, v in asdict(cfg).items())}
- 引擎提交 {commit}（engine、py/src、tables {'无改动' if clean else '有改动'}），training/*.py 的 sha256 前 12 位 {digest}
- 复现：`python -m training.ante_two {' '.join(f'--{f.name} {getattr(cfg, f.name)}' for f in fields(cfg) if f.name in ('start', 'seed') or getattr(cfg, f.name) != f.default)}`
- 训练 {rows[-1]['seconds']:.0f} 秒（不含评估）。开局数 {launched}。决策里有 {in_two:.0%} 在第二底注。

| 决策数 | 评估局数 | P1 | P2 与 95% 区间 | 六个盲注各自的通过率 |
|---:|---:|---:|---:|---|
{curve}

| 第二底注的 Boss | 开打 | 通过率 |
|---|---:|---:|
{bosses}
""")  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Config):
        kind = (lambda x: x.lower() in ("1", "true", "yes")) if f.type is bool else f.type
        parser.add_argument(f"--{f.name}", type=kind, default=f.default)
    cfg = Config(**vars(parser.parse_args()))
    out = DATA / cfg.name
    out.mkdir(parents=True)  # 已有同名结果就报错，不覆盖
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    record(cfg, out, train(cfg, out))


if __name__ == "__main__":
    main()
