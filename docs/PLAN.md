# 无小丑强化学习：第一阶段计划（模拟器与验证）

**最终目标**：小丑牌「无小丑」挑战第八底注的胜率最大。

**这一阶段只做一件事**：写一个快速的无小丑模拟器，并证明它和原版一致。训练放到下一阶段。

文中的规则有三种状态：

- **已查证**：有公开资料或真实对局记录支持，来源见附录 B。
- **玩家实测**：在真实游戏里试过。M1 仍要补上源码位置，因为模拟器要做到逐步相等。
- **待核**：凭对原版代码的了解写下的预期。M1 里必须在源码中确认，才能写进模拟器。

## 1. 关键决定

| 事项 | 决定 | 理由 |
|---|---|---|
| 开发位置 | Linux 虚拟机自己的磁盘 | 工具齐全、读写快，D 盘只提供游戏文件 |
| 标准答案 | 解包后的原版 Lua 代码，在虚拟机里无界面运行 | 规则以源码为准，不靠攻略和记忆 |
| 模拟器语言 | Rust，用 PyO3 给 Python 调用 | 搜索和训练需要大量对局，纯 Python 太慢 |
| 验证顺序 | 先逻辑核验，再蒙特卡洛，最后真机抽查 | 逻辑核验能指出是哪一步、哪个字段出错 |
| 随机数 | 两套可切换：核验用原版算法，训练用快速随机数 | 见第 8 节 |
| 动作 | 环境一次实现全部 15 种，训练时再用掩码关掉一部分 | 以后放开动作不用改环境 |

## 2. 给编码助手的规则

1. `vendor/` 里是有版权的原版代码：只读，不入库，不上传，不贴进公开文档。
2. 数值从原版的表里自动导出，不手抄。
3. 标“待核”的条目，先在源码里找到位置，记进 `docs/MECHANICS.md`，再写代码。
4. 每条规则先有对照测试，再合并实现。
5. 和原版不一致时，先当成模拟器的错。确实要保留的差异写进 `docs/DIVERGENCES.md` 并注明原因。
6. 第三方项目只用来核对，不复制代码。例如 Immolate 用的是 CC BY-NC-SA 许可。
7. 这一阶段不做：小丑、其他牌组和赌注、无尽模式、界面、训练代码。

## 3. 环境

### 3.1 放在哪里

- 仓库放在虚拟机的 `~/balatro-rl`。不要放在 `/mnt/c`、`/mnt/d` 或共享文件夹里，跨系统读写会慢很多。
- `Balatro.exe` 只从 D 盘复制一次。WSL2 里 D 盘就是 `/mnt/d`；VMware 或 VirtualBox 用共享文件夹或 `scp`。
- 12 GB 内存够用，这一阶段只用 CPU。
- Windows 上的游戏保留原样，最后真机抽查时用。
- 以后训练要用显卡时，WSL2 可以直接调用 NVIDIA 显卡，VMware 和 VirtualBox 通常不行。

### 3.2 初始化

```bash
sudo apt update
sudo apt install -y build-essential pkg-config git curl unzip luajit python3-venv
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

mkdir -p ~/balatro-rl/vendor && cd ~/balatro-rl && git init
printf 'vendor/\ndata/\ntarget/\n.venv/\n' > .gitignore

# 路径改成你自己的：Steam 里右键游戏，管理，浏览本地文件
cp "/mnt/d/SteamLibrary/steamapps/common/Balatro/Balatro.exe" vendor/
sha256sum vendor/Balatro.exe | tee vendor/Balatro.exe.sha256
unzip -q vendor/Balatro.exe -d vendor/balatro_src
cat vendor/balatro_src/version.jkr

python3 -m venv .venv && . .venv/bin/activate
pip install maturin pytest numpy scipy
```

`unzip` 会警告文件开头有多余字节，并返回退出码 1，这是正常的。

### 3.3 版本

- 预期是 1.0.1o-FULL，以 `version.jkr` 为准。版本号和 exe 哈希记进 `docs/VERSION.md`。
- 截至 2026-12-10，1.1 还没有发布。开发者说发布后 Steam 会提供可选的 1.0 分支。真机抽查必须和虚拟机里用同一个版本。

### 3.4 目录

```
balatro-rl/
  CLAUDE.md            只写一句：先读 docs/PLAN.md，遵守第 2 节
  docs/                PLAN.md  MECHANICS.md  DIVERGENCES.md  VERSION.md
  vendor/              原版 exe 和源码，仅本机
  tables/              从原版自动导出的数值表（JSON）
  oracle/              原版驱动（Lua）
  engine/              模拟器（Rust）
  diff/                对照工具
  py/                  Python 接口
  tests/               scoring  replay  montecarlo  leak
  data/                回放和日志，不入库
```

## 4. 三个部件

### 4.1 原版驱动（`oracle/`）

作用：在虚拟机里无界面地运行原版代码，给出标准答案。

- 用 LuaJIT 按 `main.lua` 的顺序加载原版代码，`love` 的画面、声音、文件、线程接口都换成空实现。必须用 LuaJIT，普通 Lua 的随机数实现不同。
- 使用一份教程已完成、内容全部解锁的存档。
- 开局时同时传入种子和无小丑挑战。界面不提供这个组合。BalatroBot 的代码就是把种子直接传给开局函数，再加一个挑战参数应该就行（待核）。
- 每执行一个动作，就推进原版的事件队列，直到队列清空、状态稳定。
- 时间由驱动推进，不读真实时钟。有人给《杀戮尖塔》做无界面版时，因为时间不走，同一个种子出现了不同的事件。
- 用 JSON Lines 收命令、回状态。命令有 `start`、`step`、`dump`、`set_state`、`call`（直接调用某个原版函数）。
- 备选：空实现写不下去时，用 LÖVE 直接运行解包后的源码。BalatroBot 的 Linux 原生模式就是这样跑的。

**不拿 BalatroBot 当标准答案**，原因有三个：

- 它依赖 Steamodded，后者改写了计分和开包代码。
- 它的开局接口只收牌组、赌注和种子，没有挑战参数。
- 它在开包时不能使用槽位里的消耗牌。

### 4.2 模拟器（`engine/`）

- 核心是一个函数：`step(state, action, rng)`。
- 随机数做成接口，原版算法和快速算法各一份实现。
- 每类随机事件用自己的随机流，名称和原版相同，核验时才能逐条对上。

### 4.3 对照工具（`diff/`）

- 两边跑同一个种子、同一串动作，每一步比较状态。
- 报告第一处不同：第几步、哪个字段、哪条随机流多走或少走了一次。
- 比较的内容：
  - 进度：阶段、底注、盲注、目标分、已得分。
  - 资源：资金、剩余出牌和弃牌次数、手牌上限、重置价格。
  - 牌：牌库（含顺序）、手牌、弃牌堆，以及每张牌的全部属性。
  - 其他：牌型等级和次数、消耗牌、商店、卡包内容、优惠券、标签、各 Boss 出现次数、每条随机流的当前值。

## 5. 里程碑

| 阶段 | 产出 | 通过标准 |
|---|---|---|
| M0 环境 | 仓库骨架、冻结的游戏文件 | 版本和哈希已记录；`cargo test` 能跑，附录 A 的 4 个测试通过 |
| M1 规则表 | `tables/*.json`、`docs/MECHANICS.md` | 7.2 节每一条都有源码位置和结论；禁用项与 7.1 节一致，优惠券效果与 7.3 节一致 |
| M2 原版驱动 | `oracle/` | 能用指定种子开无小丑；15 种动作都能执行；同一种子和动作跑两遍，状态完全相同 |
| M3 计分核心 | 随机数、牌型判断、计分、Boss 对计分的影响 | 100 万手随机牌与原版零差异 |
| M4 完整对局 | 模拟器全流程、对照工具 | 100 万步回放零差异，8.1 节的覆盖表全部达标 |
| M5 概率与真机 | 蒙特卡洛报告、真机日志 | 8.2 节所有事件通过；真机 20 局零差异 |
| M6 训练接口 | Python 包 | 信息泄露测试通过；吞吐量有实测数字；打上 v1.0 标签 |

M6 之后的第一件事：用“搜索出牌加规则商店”跑出基线胜率，再开始训练。

## 6. 动作清单（请检查）

### 6.1 全部 15 种

| 阶段 | 动作 | 参数 | 条件和说明 |
|---|---|---|---|
| 选盲注 | `PlayBlind` | 无 | 打当前盲注 |
| 选盲注 | `SkipBlind` | 无 | 只限小盲和大盲。拿到标签，失去这次的奖金和商店。标签是免费卡包时，立刻进入开包阶段 |
| 选盲注 | `RerollBoss` | 无 | 每次 $10。Director's Cut 每底注一次，Retcon 不限次 |
| 局内 | `Play` | 1 到 5 张牌 | 8 张手牌时有 218 种选法 |
| 局内 | `Discard` | 1 到 5 张牌 | 同上，需要还有弃牌次数 |
| 商店 | `BuyCard` | 单卡位置 | 塔罗牌和星球牌进槽位，需要空位；游戏牌直接进牌组 |
| 商店 | `BuyAndUse` | 单卡位置 | 买下立即使用，不占槽位。只限不用选牌的消耗牌 |
| 商店 | `BuyVoucher` | 优惠券位置 | |
| 商店 | `OpenPack` | 卡包位置 | 付钱后进入开包阶段 |
| 商店 | `Reroll` | 无 | 首次 $5，每次加 $1。只刷新单卡，不刷新卡包和优惠券 |
| 商店 | `LeaveShop` | 无 | 进入选盲注 |
| 开包 | `PickFromPack` | 第几张，加目标牌 | 超级包（Mega）可选 2 次，其他包 1 次 |
| 开包 | `SkipPack` | 无 | 放弃剩余的选择 |
| 随时 | `UseConsumable` | 槽位，加目标牌 | 范围见 6.2 |
| 随时 | `SellConsumable` | 槽位 | 换钱，也用来腾出槽位 |

一局的结束条件：打败第八底注的 Boss 记 1。任何一个盲注没打过记 0，包括牌库和手牌都空了、分数还不够的情况。

### 6.2 消耗牌在各阶段能怎么用（待核）

| 阶段 | 使用 | 卖出 |
|---|---|---|
| 选盲注 | 只限不用选牌的 | 可以 |
| 局内 | 全部 | 可以 |
| 商店 | 只限不用选牌的 | 可以 |
| 塔罗包、幻灵包 | 全部，目标是开包时发的那手牌 | 可以 |
| 星球包、标准包 | 只限不用选牌的 | 可以 |

### 6.3 选牌目标

| 目标 | 8 张手牌时的选法 | 塔罗牌 | 幻灵牌 |
|---|---|---|---|
| 不选牌 | 1 | Fool、High Priestess、Emperor、Hermit、Temperance | Familiar、Grim、Incantation、Sigil、Ouija、Immolate |
| 恰好 1 张 | 8 | Lovers（万能）、Chariot（钢铁）、Justice（玻璃）、Devil（黄金）、Tower（石头） | Talisman（金封）、Deja Vu（红封）、Trance（蓝封）、Medium（紫封）、Aura（随机版本）、Cryptid（复制 2 张） |
| 1 到 2 张 | 36 | Magician（幸运）、Empress（倍率）、Hierophant（奖励）、Strength（点数加 1）、Hanged Man（摧毁） | 无 |
| 1 到 3 张 | 92 | Star（方片）、Moon（梅花）、Sun（红桃）、World（黑桃） | 无 |
| 有顺序的 2 张 | 56 | Death：先选要被改的牌，再选照抄的牌 | 无 |
| 选不了 | 0 | Wheel of Fortune，需要小丑 | Ectoplasm、Ankh、Hex，需要小丑 |

- 星球牌都不用选牌。
- Fool、High Priestess、Emperor 需要消耗牌空位。
- Temperance 能用，但收益是 $0。
- Aura 只能选还没有版本的牌（待核）。

### 6.4 由环境自动处理，不算动作

| 内容 | 处理 | 会不会损失胜率 |
|---|---|---|
| 出牌顺序 | 自动排成倍率最高的顺序 | 不会。4,000 组随机牌各试 120 种顺序，规则每次都是最优 |
| 手牌整理 | 不提供 | 不会。死神牌的左右关系已改用有顺序的目标 |
| 结算领钱 | 自动 | 不会 |
| 在结算界面用消耗牌 | 不提供 | 不会。等进商店再用，结果不会更差 |

出牌顺序的规则：把每张计分牌看成 `m` 变成 `a*m + b`，按 `b/(a-1)` 从大到小、从左往右排。`a = 1` 的牌放最左。只有带多彩的幸运牌要按期望值来排，这种情况很少见。

### 6.5 保留下来、容易被误删的合法动作

- 出牌时带上不计分的牌，等于用一次出牌多换几张牌。这已经包含在 218 种里。
- 面对 The Psychic 出不满 5 张，或面对 The Eye 出重复牌型：合法，得 0 分，但同样能换牌（待核）。
- 开塔罗包或幻灵包时，用槽位里的塔罗牌改这手牌。
- 槽位满时，用 `BuyAndUse` 买星球牌直接升级。
- Cerulean Bell 会强制选中一张牌，出牌和弃牌都必须包含它。8 张手牌时各剩 99 种。

### 6.6 数据结构

```rust
type CardSet = u64; // 手牌位置的位掩码

enum Targets { None, Set(CardSet), Ordered { change: u8, copy_from: u8 } }

enum Action {
    PlayBlind, SkipBlind, RerollBoss,
    Play(CardSet), Discard(CardSet),
    BuyCard(u8), BuyAndUse(u8), BuyVoucher(u8), OpenPack(u8), Reroll, LeaveShop,
    PickFromPack { index: u8, targets: Targets }, SkipPack,
    UseConsumable { slot: u8, targets: Targets }, SellConsumable(u8),
}
```

用 64 位是因为 The Serpent 每次固定抽 3 张，每次只出或只弃 1 张时，默认配置下手牌能涨到 20 张。那时一次出牌有 21,699 种选法，搜索需要限流。

优惠券也会让选法变多：手牌上限 8 张时有 218 种，买满加手牌的优惠券到 10 张时有 637 种，再加 Juggle 标签到 13 张时有 2,379 种。

### 6.7 AI 能看到什么

- **看得到**：正面朝上的手牌、剩余牌库的组成、弃牌堆、牌型等级和次数、资金、剩余次数、目标分、本底注的三个盲注和两个跳过标签、商店、优惠券、消耗牌、本局出现过的 Boss。
- **看不到**：牌库顺序、背面朝下的牌是什么、没打开的卡包、随机数状态。
- **信息泄露测试**：只改动看不到的部分，`observe()` 的输出必须一字不差。

## 7. 机制清单

### 7.1 物品池（已查证，M1 用导出表复核）

| 类别 | 会出现的 | 说明 |
|---|---|---|
| 塔罗牌 | 21 张 | 禁 Judgement。Wheel of Fortune 和 Temperance 仍会出现，占位置 |
| 星球牌 | 9 张，最多 12 张 | Planet X、Ceres、Eris 要先打出过对应牌型 |
| 幻灵牌 | 15 张 | 禁 Wraith 和 The Soul；Black Hole 见 7.2 第 1 条 |
| 标签 | 底注 1 有 10 种，之后 16 种 | 禁 Uncommon、Rare、Negative、Foil、Holographic、Polychrome、Buffoon、Top-up |
| 优惠券 | 31 张 | 禁 Antimatter。Blank 会出现，但没有作用 |
| 卡包 | 塔罗、星球、标准、幻灵 | 禁小丑包 |
| 普通 Boss | 23 种 | 底注 1 到 6 依次开放到 8、18、20、21、22、23 种 |
| 终局 Boss | 2 种 | Cerulean Bell，以及目标分 300,000 的 Violet Vessel |

其他已经确定的规则：

- 打出和弃掉的牌，本回合内不会洗回牌库。牌库和手牌都空了、分数还不够，就立即输（已查证）。把牌组删光也会输（玩家实测）。
- 手牌上限降到 0 时，盲注一开始就输（已查证）。
- 回合开始时出牌次数至少是 1。The Needle 叠加 Hieroglyph 也是 1 次，不会变成 0，也不会直接输（玩家实测）。
- 玻璃牌每次出牌只判定一次碎裂，红封不会增加判定次数（已查证）。
- 用 Boss 标签重掷后，本底注不能再用 Director's Cut 重掷（已查证）。

抽光牌库在薄牌组里是真实风险。默认一回合有 7 次操作（4 次出牌加 3 次弃牌），30 张以内的牌组就可能提前抽光。加次数的优惠券买满后是 11 次操作，50 张以内都有可能。遇到 The Hook 会抽光得更快。

### 7.2 待核细节

第 3 到 19 条的预期，玩家看过，认为没有问题。

| # | 要确认的事 | 预期 | 影响 |
|---|---|---|---|
| 1 | Black Hole 会不会出现 | 未定。挑战说明没有禁用它；但源码里判断“灵魂是否被禁用”的条件，看起来把黑洞的判定也包在里面 | 概率是每张 0.3%，还是 0 |
| 2 | 同一商店连开两个塔罗包或幻灵包，手牌怎么发 | 每次都换一批新牌（玩家实测）。还要确认换法：用过的牌放到牌库底、接着往下抽，还是重新洗牌再抽 | 如果是接着往下抽，牌组够大时两批不会重复，一张牌在一个商店里最多见到一次 |
| 3 | The Hook 何时弃牌 | 计分之前 | 留在手里的钢铁牌可能先被弃掉 |
| 4 | 被 The Hook 弃掉的紫封牌 | 照样生成塔罗牌 | 紫封的价值 |
| 5 | The Arm 何时降级 | 计分之前 | 当手得分变低 |
| 6 | 失效的牌 | 仍参与牌型判断；失效的万能牌只算原花色 | 同花能不能成立 |
| 7 | The Pillar 怎么算“打出过” | 不计分的陪打牌也算 | 小盲、大盲该带哪些牌 |
| 8 | 红封的范围 | 对留在手里的钢铁牌和黄金牌也生效；幸运牌每次触发重新判定 | 蜡封的价值 |
| 9 | 利息按哪个时刻的钱算 | 黄金牌的钱先到账，再算利息 | 存钱策略 |
| 10 | The Ox 的“最常用牌型” | 何时确定、次数相同时选哪个，都要看源码 | 会不会清空资金 |
| 11 | The Tooth 能否把钱扣成负数 | 能 | 资金要用有符号整数 |
| 12 | Boss 怎么抽 | 先选本局出现次数最少的，被重掷掉的也算出现过 | 第八底注重掷一次，必定换成另一个终局 Boss |
| 13 | Hieroglyph 和 Petroglyph 减底注后 | 目标分、Boss 和商店数怎么变，要看源码 | 一局的长度不固定 |
| 14 | 商店和槽位里已有的牌 | 不会再出现在卡包里 | 留着不要的牌，能提高开出目标牌的概率 |
| 15 | Telescope 在次数相同时选哪个牌型 | 看源码 | 路线早期的选择 |
| 16 | 标签何时生效 | 免费包立刻打开；Coupon、D6、Voucher 标签在下个商店；Investment 在打败 Boss 后 | 跳盲注的估值 |
| 17 | 优惠券解锁 | 没解锁的二级券不会出现 | 真机抽查要用同样的解锁状态 |
| 18 | 开局参数 | 52 张标准牌，4 次出牌，3 次弃牌，8 张手牌，$4，2 个槽位，白注 | 一切的起点 |
| 19 | 用到 `pairs` 遍历的地方 | 找出所有会影响结果的，写死顺序 | 遍历顺序在不同环境可能不同 |
| 20 | 牌组被删光后何时判负 | 下一个盲注开始时，不是删光的当下 | 中间如果有商店，还能买标准包补牌 |
| 21 | 优惠券何时生效 | 买下立即生效，包括当前商店 | 先买 Paint Brush 再开塔罗包，会多发一张牌 |
| 22 | 买 Overstock 时补几张单卡 | 所有空格一起补满 | 先买走单卡，再买 Overstock，能多看几张 |
| 23 | 新买的游戏牌放在牌库哪里 | 和第 2 条一起看 | 同一商店后开的塔罗包能不能抽到它 |

### 7.3 优惠券改变的参数

31 张优惠券全部列在这里。数值已查证，生效时刻见 7.2 第 21 条。

**影响局内和回合结算：**

| 参数（基础值） | 优惠券 | 变化 |
|---|---|---|
| 每回合出牌次数（4） | Grabber、Nacho Tong | 各加 1 |
| 每回合弃牌次数（3） | Wasteful、Recyclomancy | 各加 1 |
| 手牌上限（8） | Paint Brush、Palette | 各加 1。开塔罗包和幻灵包时发的牌也变多 |
| 消耗牌槽位（2） | Crystal Ball | 加 1 |
| 计分 | Observatory | 槽位里每张对应牌型的星球牌，倍率乘 1.5 |
| 底注、出牌次数 | Hieroglyph | 底注减 1，每回合出牌次数减 1 |
| 底注、弃牌次数 | Petroglyph | 底注减 1，每回合弃牌次数减 1 |
| 利息上限（$5） | Seed Money、Money Tree | 变成 $10、$20 |

**影响商店和选盲注：**

| 参数（基础值） | 优惠券 | 变化 |
|---|---|---|
| 单卡位（2） | Overstock、Overstock Plus | 各加 1 |
| 价格 | Clearance Sale、Liquidation | 打七五折、五折 |
| 首次重置价格（$5） | Reroll Surplus、Reroll Glut | 各减 $2 |
| 塔罗牌权重（4） | Tarot Merchant、Tarot Tycoon | 变成 9.6、32 |
| 星球牌权重（4） | Planet Merchant、Planet Tycoon | 变成 9.6、32 |
| 游戏牌权重（0） | Magic Trick | 变成 4 |
| 商店里的游戏牌 | Illusion | 可能带强化和版本。说明里还写了蜡封，是否真的会带待核 |
| 闪箔、镭射、多彩的概率 | Hone、Glow Up | 变成 2 倍、4 倍 |
| 星球包内容 | Telescope | 必有最常用牌型对应的星球牌 |
| 塔罗包内容 | Omen Globe | 每张有 20% 概率换成幻灵牌 |
| Boss 重掷 | Director's Cut、Retcon | 每底注 1 次、不限次，每次 $10 |
| 无 | Blank | 没有作用 |

## 8. 验证方案

### 8.1 逻辑核验：同一种子，逐步相等

原版的随机结果完全由种子决定，所以核验可以要求每一步都相等，不需要靠统计。这条路已经试通：只用种子计算，就复现了 4 局真实记录里与小丑无关的随机结果，包括连续 17 张抽牌、一个商店和一个超级塔罗包（附录 A）。

| 层 | 做什么 | 通过标准 |
|---|---|---|
| L0 数值表 | 模拟器载入的表和原版导出的表逐项比较 | 完全一致 |
| L1 随机数 | 附录 A 的实现和 LuaJIT 比较 | 100 万次调用零差异（原型已通过） |
| L2 单条规则 | 随机造局面，两边各算一次：牌型、计分、商店和卡包生成、每张消耗牌、每个 Boss 和标签 | 计分 100 万手零差异，其余每类 1 万次零差异 |
| L3 整局回放 | 同种子、同动作，逐步比较 | 100 万步零差异 |

**怎样覆盖到后期。** 随机动作通常很早就输，所以 L3 要这样跑：

1. 把目标分乘以一个很小的系数，让随机动作也能走完八个底注。
2. 先随机选动作种类，再选参数。否则 436 种出牌和弃牌会淹没其他动作。
3. 一部分对局从随机改造过的中局状态开始。

**覆盖表的最低次数：**

| 对象 | 最低次数 |
|---|---|
| 每张消耗牌，在每个可用阶段 | 100 次 |
| 每个 Boss | 1,000 手 |
| 每张优惠券，买下后再打完一个底注 | 100 次 |
| 影响局内的优惠券，和 The Needle、The Water、The Manacle 的每种组合 | 100 次 |
| 牌组张数从 0 到 50 | 每种张数 100 回合 |
| 每种标签 | 100 次 |
| 强化、版本、蜡封的 180 种组合 | 每种计分 100 次 |

**必须专门构造的边界场景。** 随机对局很少碰到，每个场景跑 100 个种子：

- 牌组 0 张时进入盲注，牌组张数少于手牌上限。
- 牌组 0 张时打开塔罗包。原版的跳过按钮可能要求手上有牌，那样会卡住（待核）。
- 一回合内把牌抽光，分数够和不够各测一次。
- The Needle 加 Hieroglyph：出牌次数是 1。
- The Water 加 Petroglyph：弃牌次数不会变成负数。
- The Manacle 加 Paint Brush，以及多次 Ouija 后手牌上限很小。
- 同一商店里先买优惠券，再开包、重置或买单卡。
- 槽位满时触发蓝封和紫封。
- The Tooth 把钱扣成负数后进商店。
- The Serpent 抽到牌库见底。

另外检查一条不变量：任何没结束的局面，`legal_actions()` 都不为空。

**零差异能说明多少。** 连续 n 步零差异，只能以 95% 的把握说差异率低于 3/n。100 万步对应百万分之三。

### 8.2 蒙特卡洛：换成快速随机数后，概率不变

逻辑核验用的是原版随机数，训练时会换成快速随机数。蒙特卡洛负责证明这次替换没有改变概率。

替换的前提已经检查过。用 1,000 万个随机种子测试 6 条原版随机流，每条 2 亿次：

- 分布均匀，卡方检验没有异常。
- 玻璃牌上一次碎了之后，碎裂率是 25.005%；上一次没碎，是 24.993%。没有发现前后关联。
- 幸运牌两种奖励同时触发占 1.3341%，独立时的理论值是 1.3333%。

**判定标准**：

- 每个事件抽 2,000 万次。
- 99.9% 置信区间必须整个落在理论值的 ±2% 以内（相对误差）。概率低于 1% 的事件放宽到 ±5%。
- 只看“差异不显著”不够，那可能只是样本太少。

| 事件 | 理论值 |
|---|---|
| 商店单卡是塔罗牌、星球牌 | 各 50% * |
| 买了 Tarot Merchant、Tarot Tycoon 后，塔罗牌占比 | 70.59%、88.89% * |
| 卡包是塔罗、星球、标准 | 各 31.75% |
| 卡包是幻灵 | 4.74% |
| 星球包、幻灵包单张是 Black Hole | 0.3% 或 0，看 7.2 第 1 条 * |
| 前三类卡包的普通、巨型、超级 | 61.54%、30.77%、7.69% |
| 幻灵包的普通、巨型、超级 | 61.86%、30.93%、7.22% |
| 标准包单张带强化 | 40%，8 种均分 |
| 标准包单张是闪箔、镭射、多彩 | 4%、2.8%、1.2% |
| 标准包单张带蜡封 | 20%，4 种均分 |
| 玻璃牌碎裂 | 25% |
| 幸运牌加 20 倍率、得 $20 | 20%、6.67% |
| The Wheel 让牌背面朝下 | 14.29% |
| Aura 给闪箔、镭射、多彩 | 50%、35%、15% * |
| Sigil 的花色、Ouija 的点数 | 各 25%、各 7.69% |
| 底注 1 的标签，之后的标签 | 各 10%、各 6.25% |
| 第一张优惠券 | 16 种一级券各 6.25% |
| 底注 1 的第一个 Boss | 8 种各 12.5% |
| 第八底注的 Boss | 2 种各 50% * |

带 * 的理论值依赖待核条目，M1 确认后再定。

还要检查两类组合情况：

- **条件概率**：卡包内不重复、已有的牌不再出现、Boss 不重复、二级券需要先买一级券。
- **整局统计**：同一个固定策略，用两套随机数各跑 100 万局，比较到达的底注、资金和见到的幻灵包数量。

### 8.3 真机抽查：确认标准答案本身没被改坏

原版驱动把画面和时间都换掉了，可能引入错误，所以要和真机对一次。

- 用 Lovely 往 Windows 的游戏里注入一个小 mod，不装 Steamodded。
- 这个 mod 只做三件事：用指定种子和目标分系数开无小丑，按文件里的动作执行，每步写状态日志。
- 动作由模拟器生成，不用手打。
- 共 20 局，至少 5 局走完八个底注，逐步比较，零差异算通过。

## 9. 为训练预留的接口

| 接口 | 用途 |
|---|---|
| `reset(seed, start_state, score_scale)` | `start_state` 可以指定牌组、优惠券、资金、牌型等级和消耗牌。`score_scale` 用于课程学习：始终打满八个底注，目标分从 0.2 倍逐步升到 1 倍 |
| `legal_actions()`、`step(action)`、`observe()` | 基本循环 |
| `clone()`、`resample_hidden()` | 出牌搜索要复制局面并重新打乱看不见的牌，否则会偷看牌库顺序 |
| `set_boss(key)` | 训练时均匀抽取 Boss，避免少见的练不到 |

环境只返回通关 1、失败 0，以及每步的事件记录。引导用的奖励写在训练代码里，不进环境。

## 10. 需要你决定的事

| 问题 | 默认做法 | 影响 |
|---|---|---|
| 虚拟机是 WSL2，还是 VMware 或 VirtualBox | 按 WSL2 写 | 只影响复制文件和以后用显卡 |
| 背面朝下的牌，允许 AI 用排序推断吗？真人可以在按点数和按花色排序之间切换来猜 | 第一版不允许 | 涉及 The House、The Wheel、The Fish、The Mark，胜率会略微偏低 |
| 优惠券按全部解锁算吗 | 是 | 存档没全解锁时，真机概率会不同 |
| 模拟器用 Rust 吗 | 是 | 换成 C++ 加 pybind11 也可以，其余不变 |

## 附录 A：随机数参考实现（已通过测试）

放到 `engine/src/rng.rs`。验证情况：

- 和 LuaJIT 2.1 比较 60,001 个种子、约 120 万次调用（含 12 万次洗牌），零差异。
- 下面 4 个测试全部通过，前 3 个用的是真实对局数据。

```rust
use std::{collections::HashMap, f64::consts::PI};

/// 字符串 → [0,1)。Lua 的 `x % 1` 等于 x - floor(x)。
pub fn pseudohash(s: &str) -> f64 {
    let mut num = 1.0f64;
    for (i, &b) in s.as_bytes().iter().enumerate().rev() {
        let x = (1.1239285023 / num) * b as f64 * PI + PI * (i + 1) as f64;
        num = x - x.floor();
    }
    num
}

/// LuaJIT 2.1 的 math.random（Tausworthe，周期 2^223）
pub struct LuaRandom([u64; 4]);
impl LuaRandom {
    pub fn new(mut d: f64) -> Self {
        let (mut r, mut u) = (0x1109_0601u32, [0u64; 4]);
        for x in &mut u {
            let m = 1u64 << (r & 255);
            r >>= 8;
            d = d * PI + std::f64::consts::E;
            *x = d.to_bits();
            if *x < m { *x += m; }
        }
        let mut g = LuaRandom(u);
        for _ in 0..10 { g.step(); }
        g
    }
    fn step(&mut self) -> u64 {
        const P: [(u32, u32, u32, u32); 4] =
            [(63, 31, 18, 45), (58, 19, 28, 30), (55, 24, 7, 48), (47, 21, 8, 39)];
        let mut r = 0;
        for (z, (k, q, s, t)) in self.0.iter_mut().zip(P) {
            *z = (((*z << q) ^ *z) >> t) ^ ((*z & (u64::MAX << (64 - k))) << s);
            r ^= *z;
        }
        r
    }
    /// math.random()，范围 [0,1)
    pub fn f64(&mut self) -> f64 {
        f64::from_bits((self.step() & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000) - 1.0
    }
    /// math.random(n)，范围 1..=n
    pub fn int(&mut self, n: usize) -> usize { (self.f64() * n as f64).floor() as usize + 1 }
}

/// 一局游戏的全部随机流：每个 key 一条
pub struct Streams { seed: String, hashed: f64, state: HashMap<String, f64> }
impl Streams {
    pub fn new(seed: &str) -> Self {
        Self { seed: seed.into(), hashed: pseudohash(seed), state: HashMap::new() }
    }
    /// 对应原版 pseudoseed(key)，每调用一次，这条流前进一步
    pub fn seed(&mut self, key: &str) -> f64 {
        let seed = &self.seed;
        let st = self.state.entry(key.into()).or_insert_with(|| pseudohash(&format!("{key}{seed}")));
        let x = 2.134453429141 + *st * 1.72431234;
        *st = format!("{:.13}", x - x.floor()).parse::<f64>().unwrap().abs();
        (*st + self.hashed) / 2.0
    }
    pub fn roll(&mut self, key: &str) -> f64 { LuaRandom::new(self.seed(key)).f64() }
    pub fn pick(&mut self, key: &str, n: usize) -> usize { LuaRandom::new(self.seed(key)).int(n) }
    /// 对应 pseudoshuffle：先按创建顺序排好再洗
    pub fn shuffle<T>(&mut self, v: &mut [T], key: &str) {
        let mut g = LuaRandom::new(self.seed(key));
        for i in (1..v.len()).rev() { let j = g.int(i + 1) - 1; v.swap(i, j); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 真实对局 BBBBBBB（红牌组）：开局 8 张、打出 5 张后补的 5 张、弃 4 张后补的 4 张
    #[test]
    fn draws_match_real_run() {
        let mut deck: Vec<String> = "CDHS".chars()
            .flat_map(|s| "23456789AJKQT".chars().map(move |r| format!("{s}{r}")))
            .collect();
        Streams::new("BBBBBBB").shuffle(&mut deck, "nr1");
        deck.reverse(); // 从牌堆末尾开始抽
        let sorted = |v: &[String]| { let mut v = v.to_vec(); v.sort(); v.join(" ") };
        assert_eq!(sorted(&deck[0..8]), "C6 CA CQ D6 D7 DJ H3 S5");
        assert_eq!(sorted(&deck[8..13]), "C8 D8 H2 SJ ST");
        assert_eq!(sorted(&deck[13..17]), "C9 S3 S7 SK");
    }

    /// 真实对局 VEBROR8：超级塔罗包 = 命运之轮、太阳、星星、倒吊人、战车（塔罗编号 1 到 22）
    #[test]
    fn arcana_pack_matches_real_run() {
        let mut s = Streams::new("VEBROR8");
        let got: Vec<_> = (0..5).map(|_| s.pick("Tarotar11", 22)).collect();
        assert_eq!(got, [11, 20, 18, 13, 8]);
    }

    /// 真实对局 7IDNRIV：超级星球包第 3 张是黑洞（判定值大于 0.997）
    #[test]
    fn black_hole_matches_real_run() {
        let mut s = Streams::new("7IDNRIV");
        let hit: Vec<_> = (0..5).map(|_| s.roll("soul_Planet1") > 0.997).collect();
        assert_eq!(hit, [false, false, true, false, false]);
    }

    /// 哈希退化成 NaN 的种子，每次都得到同一个结果
    #[test]
    fn nan_seed_is_constant() {
        let mut s = Streams::new("XEQH7CP9");
        assert!((0..52).all(|_| s.pick("erratic", 52) == 52));
    }
}
```

**不要改掉 `format!("{:.13}")` 这一步。** 换成 `round(x * 1e13) / 1e13` 看起来等价，但实测约每 2,600 次调用就有一次不同，一局之内就可能走偏。

已经和真实对局对上的随机流（名称末尾的 1 是底注）：

| 随机流 | 用途 | 对上的记录 |
|---|---|---|
| `nr1` | 每回合开始洗牌 | BBBBBBB 的 17 张抽牌 |
| `cdt1` | 商店单卡的类别 | BBBBBBB：一张星球牌、一张小丑 |
| `Planetsho1` | 商店里的星球牌 | BBBBBBB：Neptune |
| `Voucher1` | 优惠券 | BBBBBBB：Hieroglyph |
| `shop_pack1` | 商店里的卡包 | BBBBBBB：标准包；QKNXF682：塔罗包 |
| `Tarotar11` | 塔罗包里的牌 | VEBROR8 的 5 张；QKNXF682 的第 1 张 |
| `soul_Planet1` | 星球包里的黑洞 | 7IDNRIV 的第 3 张 |

其余随机流的名称在 M1 从源码导出。

## 附录 B：来源

- 随机数机制，基于 1.0.1o-FULL 源码：[Balatro Pseudorandom](https://rennsax.com/posts/balatro-pseudorandom/)
- 真实对局记录：[BalatroBench](https://github.com/coder/balatrobench) 测试目录里的 BBBBBBB 日志；[BalatroBot](https://github.com/coder/balatrobot) 的 `test_pack.py` 和 `fixtures.json`。两者运行的都是装了 Steamodded 的真实游戏，用的是红牌组，不是无小丑
- 无小丑禁用项：[Dot Esports 挑战列表](https://dotesports.com/indies/news/balatro-deck-list-how-to-unlock)、[1.0.1 补丁说明](https://press-start.com.au/news/2024/04/08/the-latest-balatro-update-has-some-massive-changes-that-should-make-winning-easier/)
- 权重和概率：[RNG Mechanics Guide](https://gameplay.tips/guides/balatro-rng-mechanics-guide.html)、[Immolate](https://github.com/SpectralPack/Immolate)
- 牌抽光、手牌上限为 0 时判负：[抽光牌库](https://steamcommunity.com/app/2379780/discussions/0/4346606879508199022)、[手牌上限为 0](https://steamcommunity.com/app/2379780/discussions/0/4364626769118438446/)
- 优惠券效果：[BalatroBot API 文档](https://coder.github.io/balatrobot/api)
- Boss 效果和最低底注：[Every Boss Blind](https://gameranx.com/features/id/495212/article/balatro-every-boss-blind-explained/)
- 原版代码片段（黑洞条件、Boss 抽取、玻璃碎裂），引自补丁文件：[Steamodded](https://github.com/Steamodded/smods)
- 用排序推断背面朝下的牌：[Epic Games 入门指南](https://store.epicgames.com/news/the-basics-of-balatro-guide-essential-tips-and-strategies-for-your-first-runs?lang=en-US)
- 无界面版的时间陷阱：[Debug the Spire](https://dev.to/doronsinger/part-5-debug-the-spire-1pjl)
- 1.1 的发布状态：[Balatro HQ](https://balatrohq.com/news/patches/)
- WSL 文件位置建议：[Microsoft Learn](https://learn.microsoft.com/en-us/windows/wsl/setup/environment)
