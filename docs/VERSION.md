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
| LuaJIT | 2.1.1761786044（Ubuntu 包 2.1.0+openresty20251030-1） |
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
