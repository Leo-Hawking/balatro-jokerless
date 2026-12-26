"""第一底注训练（training-plan 04b 的 W、F、M 三条路线）。

    python -m training.ante_one --route W --seed 1          # 约 1 分钟
    python -m training.ante_one --route W --seed 1 --warmup 50000 --tag warm50k
    python -m training.report W-s1 W-s1-warm50k             # 对比两次运行，立即出结果

结果写进 data/training/<编号>/：run.md 是实验记录，metrics.jsonl 每次更新一行，evals.jsonl 每个检查点一行，
roots_*.npz 是逐根结果，policy_*.pt 是策略快照。
"""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
from dataclasses import asdict, dataclass, fields
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # 同一种子重跑得到同一结果

import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import splits  # noqa: E402
from .baselines import rule  # noqa: E402
from .encoding import DEVICE  # noqa: E402
from .evaluate import greedy, run, summary  # noqa: E402
from .models import PlayNet  # noqa: E402
from .ppo import Games, clock, collect, ratio_error, update  # noqa: E402
from .runner import Launcher, build_anchors  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ROUTES = ("W", "F", "M")
CHECKS = (25_000, 50_000, 100_000, 150_000, 200_000, 250_000)


@dataclass(frozen=True)
class Config:
    route: str = "W"
    warmup: int = 25_000  # 只对 W 有效。混合段相应增减，总量不变；0 就是 M
    seed: int = 1
    dev: str = "main"  # main 是固定的 4,096 局；pilot 是调参用的轮换清单
    tag: str = ""
    lr: float = 3e-3  # 计划初值 1e-4 学不动；在轮换 Dev 上用路线 W 的两个初始化试过 1e-4 到 3e-3
    envs: int = 250  # envs × steps 要能整除各段预算
    steps: int = 25
    epochs: int = 2
    minibatch: int = 256
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad: float = 0.5
    lam: float = 0.95
    width: int = 64
    draws: bool = True  # 补牌概率特征，关掉就是 E10.1-A

    @property
    def name(self):
        return "-".join(x for x in ("E10.1b", self.route, f"s{self.seed}", self.tag) if x)

    @property
    def stages(self):
        """(任务, 是否混合入口, 出牌决策数)。small 是首个小盲的单盲热身，ante 是连打真实第一底注。"""
        if self.route == "F":
            return [("ante", False, 250_000)]
        warmup = self.warmup if self.route == "W" else 0
        return [s for s in (("small", False, warmup), ("ante", True, 200_000 - warmup), ("ante", False, 50_000)) if s[2]]


def train(cfg, out):
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    dev = splits.DEV if cfg.dev == "main" else splits.DEV_PILOT
    net = PlayNet(cfg.width).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, fused=DEVICE.type == "cuda")
    size = cfg.envs * cfg.steps
    stages = cfg.stages
    assert all(n > 0 and n % size == 0 for _, _, n in stages) and all(c % size == 0 for c in CHECKS), f"各段决策数要是 {size} 的倍数"

    begin, paused, evals = clock(), 0.0, []
    anchors = build_anchors(splits.ANCHOR_ROOTS, rule(True), out / "anchors.jsonl") if any(m for _, m, _ in stages) else []
    anchor_seconds = clock() - begin
    launch = Launcher(cfg.seed, anchors)
    print(f"{cfg.name}：{sum(p.numel() for p in net.parameters()):,} 个参数，练习入口 {len(anchors)} 个（{anchor_seconds:.1f} 秒）", flush=True)

    def check(seen):
        nonlocal paused
        t = clock()
        result = run(dev, greedy(net, cfg.draws))
        np.savez_compressed(out / f"roots_{seen}.npz", **result)
        torch.save({"net": net.state_dict(), "config": asdict(cfg), "seen": seen}, out / f"policy_{seen}.pt")
        s = {"seen": seen, "seconds": round(t - begin - paused, 2), **summary(result)}
        evals.append(s)
        with (out / "evals.jsonl").open("a") as f:
            f.write(json.dumps(s) + "\n")
        print(
            f"  {seen:>7,} 决策 {s['seconds']:>5.1f} 秒 | 小盲 {s['small']:.1%} 大盲 {s['big']:.1%} Boss {s['boss']:.1%}"
            f" | P1 {s['P1']:.1%} [{s['P1_ci'][0]:.1%}, {s['P1_ci'][1]:.1%}] | 每局弃牌 {s['discards']:.1f}",
            flush=True,
        )
        paused += clock() - t

    check(0)
    seen, ratio, task_now, env_steps = 0, None, stages[0][0], 0
    for task, mixed, budget in stages:
        if task != task_now:  # 回报的含义变了：保留策略，换掉价值头和它的动量
            for p in net.value.parameters():
                opt.state.pop(p, None)
            net.reset_value()
            opt.param_groups[0]["params"] = list(net.parameters())
            task_now = task
        games = Games(cfg.envs, launch, task, mixed)  # 每段都从新开局或新恢复的入口开始，不带上一段的半局
        for _ in range(budget // size):
            t = clock()
            batch = collect(net, games, cfg.steps, cfg.lam, cfg.draws)
            if ratio is None:
                ratio = ratio_error(net, batch)
                assert ratio < 1e-5, f"更新前概率比偏离 1 达 {ratio:.1e}"
            t_update = clock()
            stats = update(net, opt, batch, cfg)
            seen += size
            ended, games.done = games.done, []
            by = {e: [sum(ok for k, ok in ended if k == e), sum(k == e for k, _ in ended)] for e in ("new", "Big", "Boss")}
            ticks, games.ticks = games.ticks, dict.fromkeys(games.ticks, 0)
            row = {
                "seen": seen, "task": task, "mixed": mixed, "seconds": round(clock() - begin - paused, 2), "collect": round(t_update - t, 3),
                "update": round(clock() - t_update, 3), "won_ended": by, "decisions": ticks, "return": batch["ret"].mean().item(), **stats,
            }  # fmt: skip
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            if seen in CHECKS:
                check(seen)
        env_steps += games.env_steps
    return {
        "evals": evals, "ratio": ratio, "anchor_seconds": anchor_seconds, "anchors": len(anchors), "launched": launch.count,
        "env_steps": env_steps, "gpu_mb": torch.cuda.max_memory_allocated() // 2**20 if DEVICE.type == "cuda" else 0,
        "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    }  # fmt: skip


# ---------------------------------------------------------------- 实验记录（training-plan/RUN_TEMPLATE.md）


def code_version():
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    digest = hashlib.sha256()
    for path in sorted((ROOT / "training").glob("*.py")):
        digest.update(path.read_bytes())
    return git("rev-parse", "--short", "HEAD"), git("status", "--porcelain", "--", "engine", "py/src", "tables") == "", digest.hexdigest()[:12]


def record_before(cfg, out):
    commit, clean, digest = code_version()
    dev = splits.DEV if cfg.dev == "main" else splits.DEV_PILOT
    gpu = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "无"
    stages = "；".join(f"{'单盲热身' if t == 'small' else '第一底注'}{'，混合入口' if m else '，默认开局'} {n:,}" for t, m, n in cfg.stages)
    settings = "、".join(f"{f.name}={getattr(cfg, f.name)}" for f in fields(cfg) if f.name != "warmup" or cfg.route == "W")
    (out / "run.md").write_text(f"""# {cfg.name}

## 开跑前

| 项目 | 本轮约定 |
|---|---|
| 阶段与问题 | E10.1b，路线 {cfg.route}：{stages}（单位为出牌决策） |
| 引擎与规则表 | 提交 {commit}，engine、py/src、tables {'无改动' if clean else '**有未提交改动**'} |
| 训练代码 | training/*.py 的 sha256 前 12 位 {digest} |
| 固定搭档 | B0 不购物，不跳盲，不重掷。score_scale=1.0 |
| 奖励 | 热身：过关 1 + 0.2×本盲进度。第一底注：打过底注 1 的 Boss 给 1，其余 0。γ=1，λ={cfg.lam} |
| 练习入口 | G2+B0 走 Train 根 {splits.ANCHOR_ROOTS[0]}–{splits.ANCHOR_ROOTS[-1]}，到达即存。按启动局数 50% 新局、25% 大盲、25% Boss，恢复时重抽未知未来 |
| 评估 | {'固定 Dev' if cfg.dev == 'main' else '调参用轮换 Dev'} 根 {dev[0]}–{dev[-1]}，共 {len(dev):,} 局，贪心、无搜索。主指标 P1，分母为全部开局 |
| Train 新局 | 根从 {splits.train_root(cfg.seed, 0)} 起；分支种子从 {splits.branch_seed(cfg.seed, 0)} 起。与 Diagnostics、Dev、Test 不重叠（测试检查） |
| 参数 | {settings} |
| 数据约定检查 | `pytest tests/training`：候选与合法动作、预览与引擎、补牌概率与穷举、奖励手算表、信息泄露、入口重放、更新前概率比 |
| 设备 | {gpu}，torch {torch.__version__}，Python {platform.python_version()}，FP32 |
| 复现 | `python -m training.ante_one {' '.join(f'--{f.name} {getattr(cfg, f.name)}' for f in fields(cfg) if f.name in ('route', 'seed') or getattr(cfg, f.name) != f.default)}` |
""")  # fmt: skip


def record_after(cfg, out, r):
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    last, train_seconds = r["evals"][-1], rows[-1]["seconds"]
    table = "\n".join(
        f"| {e['seen']:,} | {e['seconds']:.0f} | {e['small']:.2%} | {e['reach_big']:,} → {e['reach_boss']:,} | {e['reach_boss']:,} → {e['pass_boss']:,}"
        f" | **{e['P1']:.2%}** [{e['P1_ci'][0]:.2%}, {e['P1_ci'][1]:.2%}] | {e['discards']:.2f} |" for e in r["evals"]
    )  # fmt: skip
    bosses = "\n".join(f"| {b} | {k[0]} | {k[1]} | {k[1] / max(k[0], 1):.1%} |" for b, k in last["by_boss"].items())
    first = next((x["seen"] for x in rows if x["task"] == "ante" and any(w for w, _ in x["won_ended"].values())), None)
    ticks = {name: sum(x["decisions"].get(e, 0) for x in rows if x["mixed"]) for e, name in (("new", "新局"), ("Big", "大盲"), ("Boss", "Boss"))}
    share = "、".join(f"{name} {n:,}（{n / sum(ticks.values()):.0%}）" for name, n in ticks.items()) if any(ticks.values()) else "没有混合阶段"
    with (out / "run.md").open("a") as f:
        f.write(f"""
## 结束后

自然新局，每个检查点都是同一批根。

| 决策数 | 训练秒数 | 过小盲 | 开打大盲 → 过 | 开打 Boss → 过 | P1 与 95% 区间 | 每局弃牌 |
|---:|---:|---:|---:|---:|---:|---:|
{table}

| 最后一个检查点的 Boss | 开打 | 通过 | 通过率 |
|---|---:|---:|---:|
{bosses}

- **训练过程**　更新前概率比最大偏差 {r['ratio']:.1e}。第一次出现打过 Boss 的训练局是在 {first or '无'} 决策以内。末次更新 KL {rows[-1]['kl']:.4f}、裁剪占比 {rows[-1]['clipped']:.1%}、熵 {rows[-1]['entropy']:.2f}、价值解释度 {rows[-1]['explained']:.2f}。
- **资源**　训练 {train_seconds:.0f} 秒（含建入口 {r['anchor_seconds']:.1f} 秒，不含评估），{rows[-1]['seen'] / train_seconds:,.0f} 决策/秒。启动局数 {r['launched']}，引擎步数 {r['env_steps']:,}。显存峰值 {r['gpu_mb']:,} MB，内存峰值 {r['rss_mb']:,} MB。
- **混合阶段各入口的决策数**　{share}。
- **候选规模**　8 张手牌且可弃时 436 个，The Manacle 下 7 张手牌 238 个，没有弃牌次数时减半。没有截断。
""")  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Config):
        kind = (lambda x: x.lower() in ("1", "true", "yes")) if f.type is bool else f.type
        parser.add_argument(f"--{f.name}", type=kind, default=f.default)
    cfg = Config(**vars(parser.parse_args()))
    out = ROOT / "data" / "training" / cfg.name
    out.mkdir(parents=True)  # 已有同名结果就报错，不覆盖
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    record_before(cfg, out)
    record_after(cfg, out, train(cfg, out))
    print(f"记录：{out / 'run.md'}")


if __name__ == "__main__":
    main()
