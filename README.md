# 小丑牌「无小丑」挑战模拟器

用 Rust 写的《小丑牌》（Balatro）无小丑挑战模拟器，带 Python 训练接口。规则与原版 1.0.1o-FULL 逐步对照过。最终目标是训练一个能打过第八底注的模型。

**现状**：第一阶段（模拟器与验证，M0 到 M6）已完成，标签 `v1.0`。还没有开始训练，也没有基线胜率。

**下一步**：用“搜索出牌加规则商店”跑出基线胜率，再开始训练（PLAN 第 5 节）。

## 先看哪份文档

| 要做什么 | 看这里 |
|---|---|
| 了解做了什么、验证到什么程度 | [docs/report.html](docs/report.html)，用浏览器打开 |
| 用 Python 接口写搜索或训练 | [docs/API.md](docs/API.md) |
| 改规则代码 | [docs/PLAN.md](docs/PLAN.md) 第 2 节的规则，[docs/MECHANICS.md](docs/MECHANICS.md) 的源码位置和结论 |
| 构建、测试、重跑对照 | [docs/VERSION.md](docs/VERSION.md) |
| 操作原版驱动、真机抽查 | [oracle/README.md](oracle/README.md) |
| 验证原始结果 | [docs/MONTE_CARLO.md](docs/MONTE_CARLO.md)、[docs/REAL_GAME.md](docs/REAL_GAME.md)、[docs/DIVERGENCES.md](docs/DIVERGENCES.md) |

## 快速开始

需要 Rust 1.100、Python 3.14。不需要游戏文件：

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install "maturin>=1.17,<2" pytest numpy scipy
maturin develop --release -m py/Cargo.toml
cargo test --release
pytest tests/leak
```

与原版对照的测试还需要 `vendor/` 里的游戏文件，要用自己买的游戏按 PLAN 3.2 节准备。没有时相关测试会跳过。

## 目录

| 目录 | 内容 |
|---|---|
| `engine/` | 模拟器。`game.rs` 流程，`score.rs` 计分，`rng.rs` 两套随机数，`env.rs` 训练接口，`observe.rs` 看得到的内容 |
| `py/` | Python 绑定，类型说明在 `balatro_rl.pyi` |
| `oracle/` | 无界面运行原版代码，给出标准答案；`real/` 是真机抽查 |
| `diff/` | 对照工具：计分、整局回放、蒙特卡洛、真机日志核对 |
| `tables/` | 从原版导出的数值，由 `oracle/export_tables.lua` 生成，不手改 |
| `tests/` | Python 测试 |
| `vendor/`、`data/` | 原版游戏文件、真机日志。只在本机，不入库 |

## 给接手的 agent

- **改了 `engine/src/` 里的规则**，至少跑 `cargo test --release` 和 `pytest`；发布新版本前重跑 100 万步回放（26 个进程约 40 分钟）和蒙特卡洛（24 个进程约 17 分钟）。
- **训练和搜索只从 `observe()` 取信息。** `clone()` 会连牌库顺序和随机数一起复制，搜索前先调用 `resample_hidden()`。
- **不要用原版种子训练。** 整数种子走快速随机数，字符串种子只用来复现原版对局。
- **`cargo` 没有输出、一直卡住**时，在命令前加 `RUSTC_WRAPPER=`，绕过 `sccache`。
- **回放和其他重活不要同时跑**，否则 `test_replay.py` 会慢很多。
- **`oracle/real/` 会在 Windows 桌面上启动游戏副本**，运行前先征得用户同意。
- `vendor/` 不入库、不上传、不贴进文档。
