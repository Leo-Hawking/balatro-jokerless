# 版本记录

## 原版游戏

| 项 | 值 |
|---|---|
| 版本（`version.jkr`） | 1.0.1o-FULL |
| 平台标记 | PROD_PC_Console |
| `Balatro.exe` 大小 | 56,381,239 字节 |
| `Balatro.exe` SHA-256 | `0d75fe164accf3312734d4b37ac98788dd15f0b8e4f9bb8b7f90c4e59de93f47` |
| 冻结日期 | 2026-12-24 |

真机抽查必须用同一个版本。核对：`cd vendor && sha256sum -c Balatro.exe.sha256`

## 工具链

| 工具 | 版本 |
|---|---|
| LuaJIT（Linux） | 2.1.1761786044（Ubuntu 包 2.1.0+openresty20251030-1） |
| LuaJIT（游戏自带 `lua51.dll`） | 2.0.5。和上面那份的 `pairs` 顺序不同，见 MECHANICS 第 19 条 |
| Rust | 1.100.1 |
| Python | 3.14 |

LuaJIT 可以用 `sudo apt install luajit` 装，也可以不用 root，解包到仓库里：

```bash
mkdir -p .tools/deb && cd .tools/deb
apt-get download luajit libluajit-5.1-2
for d in *.deb; do dpkg-deb -x "$d" ../luajit; done
```

`oracle/luajit` 会自动选用找得到的那一份。

## 构建和测试

```bash
cargo test
source .venv/bin/activate
maturin develop --release -m py/Cargo.toml
pytest
```

原版驱动的测试约 2 分钟。拆成几组同时跑只要半分钟，例如 `pytest tests/test_oracle.py -k settled`。

计分对照可以单独跑，`--full` 走完整的出牌流程，`--seed` 换一批局面：

```bash
cargo run --release -p balatro-diff -- --hands 1000000
cargo run --release -p balatro-diff -- --full --hands 1500
```

整局回放对照。100 万步用 26 个进程约 30 分钟，步数达到 100 万时覆盖表也必须达标，否则返回非零：

```bash
cargo run --release -p balatro-diff -- --replay --steps 1000000 --jobs 26
cargo run --release -p balatro-diff -- --replay --seed 1 --game 25    # 单独重跑一局，打印每一步
```

`--speed` 是原版动画的倍速，默认 4096，只影响等待时间；`--speed 4` 是游戏自带的最高速度，用来抽查倍速没有改变结果。

蒙特卡洛，结果写进 [MONTE_CARLO.md](MONTE_CARLO.md)：

```bash
cargo run --release -p balatro-diff -- --monte-carlo --jobs 26 --output docs/MONTE_CARLO.md
```

信息泄露测试和训练接口（包含在上面的 `cargo test` 和 `pytest` 里），说明和吞吐量见 [API.md](API.md)：

```bash
cargo test --release -p balatro-engine --test leak
pytest tests/leak
```

真机抽查的步骤见 [oracle/README.md](../oracle/README.md)。

如果 `cargo` 没有输出、一直卡住，多半是 `sccache` 的服务没起来，在命令前加 `RUSTC_WRAPPER=` 即可绕过。

依赖游戏 DLL 的测试在 WSL2 里通过 PowerShell 运行，默认读 D 盘的游戏目录；路径不同时设置 `BALATRO_DIR`。找不到时会跳过。

## 重新导出数值表

```bash
oracle/luajit oracle/export_tables.lua vendor/balatro_src tables
oracle/win/run.sh oracle/win/hand_order.lua <任意空文件> tables/hand_pairs_order.json
```
