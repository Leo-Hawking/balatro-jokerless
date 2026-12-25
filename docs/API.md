# 训练接口

Python 包 `balatro_rl`，类型说明在 [py/balatro_rl.pyi](../py/balatro_rl.pyi)。安装：`maturin develop --release -m py/Cargo.toml`。

```python
import random
from balatro_rl import Env

env, done = Env(seed=1, score_scale=0.2), False
while not done:
    seen = env.observe()
    action = random.choice(env.legal_actions())
    reward, done, events = env.step(action)   # 通关 1，其余 0
```

| 方法 | 说明 |
|---|---|
| `Env(seed, start_state=None, score_scale=1.0)`、`reset(...)` | 整数种子用快速随机数，训练用这个；字符串（1 到 8 位，`1-9A-Z`）是原版种子，结果和原版游戏逐步相同 |
| `observe()` | 看得到的局面，一个字典 |
| `legal_actions()` | 全部合法动作。没结束时一定不为空 |
| `step(action)` | 返回 `(reward, done, events)`。非法动作抛 `ValueError`，局面不变 |
| `clone()` | 完整复制，**包括看不见的部分和随机数** |
| `resample_hidden(seed=None)` | 重新抽取所有看不见的东西和以后的随机数，`observe()` 不变 |
| `set_boss(key)` | 换掉本底注的 Boss，不受出现底注限制。可选的见 `BOSSES` |

搜索时先复制再重抽，否则会偷看牌库顺序：

```python
trial = env.clone()
trial.resample_hidden()
trial.step(action)
```

完整一点的例子：每个候选动作重抽几次、随机打到本回合结束，选平均得分最高的。它只示范接口怎么用，不是认真的策略。

```python
import random
from balatro_rl import Env

def rollout(env, action, seed):
    """重抽后走这一步，再随机出牌到回合结束，返回这一回合的得分。"""
    trial, rng, score = env.clone(), random.Random(seed), 0.0
    trial.resample_hidden(seed)
    while True:
        _, done, events = trial.step(action)
        score += sum(e[4] for e in events if e[0] == "hand_scored")
        if done or trial.observe()["phase"] != "hand":
            return score
        action = rng.choice([a for a in trial.legal_actions() if a[0] in ("play", "discard")])

def choose(env, rng):
    actions = env.legal_actions()
    if env.observe()["phase"] != "hand":
        return rng.choice(actions)
    some = rng.sample(actions, min(30, len(actions)))
    return max(some, key=lambda a: sum(rollout(env, a, seed) for seed in range(8)))

env, rng, done = Env(1, score_scale=0.2), random.Random(0), False
while not done:
    reward, done, events = env.step(choose(env, rng))
print("通关" if reward else "失败", env.observe()["ante"])
```

## 自定义开局

`start_state` 里没写的部分和正常开局相同：

```python
{
    "deck": [("Spades", 14), ("Hearts", 2, "m_glass", "polychrome", "Red")],  # 花色、点数、强化、版本、蜡封
    "vouchers": ["v_paint_brush", "v_palette"],  # 二级券要带上一级券
    "dollars": 20,
    "levels": {"Pair": 3},
    "consumables": ["c_death"],                  # 只能是塔罗牌和星球牌
}
```

带 Hieroglyph 或 Petroglyph 开局时，次数照减，底注仍从 1 开始。

## 动作

位置从 0 起。手牌用位掩码表示，第 n 位是 `observe()["hand"]` 的第 n 张。

| 动作 | 写法 |
|---|---|
| 选盲注 | `("play_blind",)`、`("skip_blind",)`、`("reroll_boss",)` |
| 出牌、弃牌 | `("play", 0b10110)`、`("discard", 0b1)` |
| 商店 | `("buy_card", i)`、`("buy_and_use", i)`、`("buy_voucher", i)`、`("open_pack", i)`、`("reroll",)`、`("leave_shop",)` |
| 开包 | `("pick", i, 目标)`、`("skip_pack",)` |
| 消耗牌 | `("use", 槽位, 目标)`、`("sell", 槽位)` |

目标是 `None`、手牌位掩码，或 Death 用的 `(被改的牌, 照抄的牌)`。出牌的先后顺序自动排成倍率最高的。

## observe() 的字段

一张牌是 `(花色, 点数, 强化, 版本, 蜡封, 本底注打出过, 失效)`，点数 2 到 14，14 是 A。其余名字都是原版的 key，完整列表见 `HANDS`、`CONSUMABLES`、`VOUCHERS`、`TAGS`、`PACKS`、`BOSSES`、`ENHANCEMENTS`、`EDITIONS`、`SEALS`、`SUITS`。

| 字段 | 含义 |
|---|---|
| `phase` | `blind_select`、`hand`、`shop`、`tarot_pack`、`planet_pack`、`spectral_pack`、`standard_pack`、`won`、`lost` |
| `ante`、`round`、`dollars`、`chips`、`target`、`score_scale` | 底注、回合、资金、已得分、当前目标分（不在局内是 0）、目标分系数 |
| `next_blind`、`blinds`、`targets` | 正在打或下一个盲注的位置；本底注的三个盲注和目标分 |
| `skip_tags`、`orbital` | 跳过小盲、大盲的标签；标签是 Orbital 时升级哪个牌型 |
| `boss_rerolled`、`bosses_used` | 本底注重掷过没有；每个 Boss 出现过几次 |
| `eye_used`、`mouth_hand` | The Eye 用过的牌型、The Mouth 锁定的牌型 |
| `hands_left`、`discards_left`、`hands_played`、`discards_used` | 本回合剩余和已用的次数 |
| `round_hands`、`round_discards`、`hand_size`、`extra_hand_size` | 每回合的次数、手牌上限、其中 Juggle 临时加的部分 |
| `hand`、`forced` | 手牌，暗牌是 `None`，排在最后；被 Cerulean Bell 强制选中的位置 |
| `deck_count`、`unseen` | 牌库张数；所有没见到的牌，等于牌库加暗牌 |
| `discard`、`discard_hidden` | 弃牌堆里看得见的牌；没翻开就弃掉的张数 |
| `levels`、`times_played`、`visible_hands` | 牌型等级、打出次数、已发现的牌型 |
| `most_played`、`last_hand`、`total_hands_played`、`unused_discards`、`skips` | The Ox 针对的牌型、上一手牌型，以及几种标签要用的计数 |
| `consumables`、`consumable_slots`、`last_used` | 消耗牌和卖价、槽位数、The Fool 会复制的牌 |
| `vouchers`、`voucher`、`tags` | 已买的优惠券；本底注的优惠券，没露面时是 `None`；手里的标签 |
| `shop`、`shop_vouchers`、`shop_packs`、`reroll_cost` | 商店里的东西和价格 |
| `pack`、`pack_choices` | 打开的卡包、还能选几张 |

## 事件

`step` 返回这一步发生的事，引导用的奖励由训练代码自己算：

`("blind_started", 盲注, 目标分)`、`("hand_scored", 牌型, 筹码, 倍率, 得分)`、`("hook_discarded", 张数)`、`("blind_defeated", 盲注, 结算收入)`、`("card_added", 牌)`、`("card_destroyed", 牌)`、`("consumable_created", 消耗牌)`、`("tag_gained", 标签)`、`("tag_used", 标签)`、`("level_changed", 牌型, 新等级)`、`("dollars_changed", 净变化)`、`("won",)`、`("lost",)`。

## 哪些看不到

看不到牌库顺序、暗牌、没打开的卡包、随机数状态，以及第一个商店之前的优惠券。几处容易漏的：

- **暗牌算在 `unseen` 里。** 只列牌库的话，少了哪张，暗牌就是哪张。
- **暗牌的位置是随机的。** 原版手牌按点数排好，夹在 K 和 10 之间的暗牌只能是 Q 或 J。PLAN 第 10 节定了不允许这样推断。
- **暗牌弃掉后仍是暗牌**，回合结束才公开；打出就公开。
- **被消耗牌改过的暗牌会公开**，原版里也看得到。依据见 [MECHANICS.md](MECHANICS.md) 的“看得到什么”。

`resample_hidden()` 的结果只取决于看得到的内容、玩家见过的内容和种子。两处例外按玩家的记忆处理：同一商店里用过的手牌留在牌库底，The Mark 的暗牌只会是人头牌。从得分倒推暗牌之类的推理不做。

## 信息泄露测试

[engine/tests/leak.rs](../engine/tests/leak.rs) 随机打 3,000 局，所有 Boss 都遇到过，其中一半给遮牌的 Boss。每一步随机改掉看不到的部分，`observe()` 和 `legal_actions()` 必须完全相同；共 20 万个局面，每个改 2 次。另外检查：

- 两个只差在隐藏内容的局面，用同一种子重抽后完全相同，说明重抽没有偷看。
- 重抽后每张没见到的牌机会均等；暗牌的先后和点数无关。

测试本身也验证过：故意改错 16 处，检出 15 处。剩下一处是去掉列动作前的重新排列，结果本来就相同，不算泄露。

[tests/leak/test_env.py](../tests/leak/test_env.py) 从 Python 一侧再查一遍，并测试自定义开局、非法动作和 `set_boss`。

## 吞吐量

2026-12-25 在 AMD Ryzen 9 9955HX（16 核 32 线程，WSL2）上实测。局面取自随机对局，目标分系数 0.001。

| 操作，单线程 | Rust | Python |
|---|---|---|
| `clone` | 0.15 微秒 | 0.14 微秒 |
| `clone` + `step` | 0.63 微秒 | 0.89 微秒 |
| `clone` + `resample_hidden` | 0.94 微秒 | 0.96 微秒 |
| `observe` | 2.1 微秒 | 11.6 微秒 |
| `legal_actions` | 1.2 微秒 | 6.7 微秒 |

| 完整的随机对局 | Rust | Python |
|---|---|---|
| 单线程，不观察 | 675,000 步/秒 | 133,000 步/秒 |
| 单线程，每步观察 | 274,000 步/秒 | 51,000 步/秒 |
| 16 线程（Python 是 16 进程），每步观察 | 3,196,000 步/秒 | 559,000 步/秒 |

Python 的时间主要花在生成字典和元组上。以后训练时如果卡在这里，可以把编码成数组的工作放进 Rust。

重新测量：

```bash
cargo run --release -p balatro-engine --example throughput
python py/bench.py
```
