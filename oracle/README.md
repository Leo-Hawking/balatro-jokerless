# 原版驱动

无界面运行解包后的原版代码，给出标准答案。需要 `vendor/balatro_src`，准备方法见 [docs/VERSION.md](../docs/VERSION.md)。

```python
from client import Oracle
with Oracle() as o:
    o.start("BBBBBBB")
    state = o.step("play_blind")
    state = o.step("play", cards=[1, 2])
```

也可以直接运行 `oracle/luajit oracle/driver.lua vendor/balatro_src tables`，每行一个 JSON 命令，每行一个 JSON 回复。设置 `ORACLE_DEBUG=1` 时，原版的 `print` 输出到标准错误。

## 命令

| 命令 | 参数 | 作用 |
|---|---|---|
| `start` | `seed`；可选 `speed`（默认 4）、`score_scale` | 用指定种子开无小丑。`score_scale` 缩放目标分，只供测试 |
| `step` | `action` 和动作参数 | 执行一个动作，推进到下一次需要决定时 |
| `dump` | 可选 `wait` | 返回状态。`wait` 表示先空转若干帧 |
| `set_state` | `state` | 直接改状态，字段见 `driver.lua` 的 `simple` 和 `commands.set_state` |
| `call` | `func`、`args`；可选 `settle` | 调用原版函数，如 `G.GAME.blind:get_type`。参数 `{"$": "G.hand.cards.1"}` 表示原版对象 |

`score_batch` 供 `diff/` 批量对照计分用，格式见 [lib/score_batch.lua](lib/score_batch.lua)。它跳过动画，用完进程就退出。

成功时返回 `{"ok":true,"frames":…,"state":…,"result":…}`。动作不合法时返回 `{"ok":false,"illegal":原因}`，状态不变。其他错误返回 `{"ok":false,"error":原因}`，这时应当重启驱动。加上 `"quiet":true` 则只返回阶段，不返回完整状态。

## 动作

`play_blind`、`skip_blind`、`reroll_boss`、`play {cards}`、`discard {cards}`、`buy_card {index}`、`buy_and_use {index}`、`buy_voucher {index}`、`open_pack {index}`、`reroll`、`leave_shop`、`pick {index, targets}`、`skip_pack`、`use {index, targets}`、`sell {index}`

- 位置都从 1 开始，对应状态里各数组的顺序。
- `cards` 和 `targets` 的次序就是想要的从左到右的次序，驱动会先换好位置，相当于玩家拖动手牌。Death 把左边的牌变成右边那张。
- 结算领钱自动完成。

## 和直接玩原版的区别

- 没有画面、声音和存档；时间由驱动按每帧 1/60 秒推进，不读真实时钟。
- 内容全部解锁，教程已完成，动画 4 倍速。
- 牌型表按游戏自带 LuaJIT 的顺序遍历（MECHANICS 第 19 条）。
- 牌组 0 张时允许跳过卡包（[docs/DIVERGENCES.md](../docs/DIVERGENCES.md)）。
