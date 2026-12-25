# 机制清单

依据 1.0.1o-FULL 源码。位置写成 `文件:行号`，相对 `vendor/balatro_src/`；只写位置和结论，不贴原版代码。

文件简写：`SE` = functions/state_events.lua，`CE` = functions/common_events.lua，`MF` = functions/misc_functions.lua，`BC` = functions/button_callbacks.lua，`UI` = functions/UI_definitions.lua。

状态：**已确认**（与 PLAN 预期一致）、**已修正**（与预期不同，或原先未定，以源码为准）、**已补充**（预期正确，但源码里还有会影响结果的细节）。

结论来自读源码。已经和原版逐手对照过的：“计分”一节全部，以及第 3、5、6 条和第 8、10、11 条里与出牌计分有关的部分（100 万手零差异，`tests/test_scoring.py`）；第 19 条单独实测过。其余在 M4 整局回放时对照。

## 待核细节（PLAN 7.2 节）

| # | 要确认的事 | 状态 | 源码位置 | 结论 |
|---|---|---|---|---|
| 1 | Black Hole 会不会出现 | 已修正 | CE:2088、CE:2022 | **不会，概率是 0。** 黑洞的判定整个包在“灵魂没有被禁用”的条件里，而挑战禁用了灵魂。黑洞在普通抽取里也总是不可用。`soul_*` 随机流因此从不前进 |
| 2 | 同一商店连开两个包，手牌怎么发 | 已确认 | BC:2592、cardarea.lua:34、cardarea.lua:77 | 开包结束时手牌按从左到右逐张放到牌库底，不重新洗牌，下一包接着往下抽。洗牌只发生在开局、结算领钱（BC:2918）和回合开始（SE:344）。所以手牌的排列顺序会影响之后抽到什么 |
| 3 | The Hook 何时弃牌 | 已确认 | SE:488、blind.lua:466 | 计分之前。先把出的牌移走，再从剩下的手牌随机弃最多 2 张 |
| 4 | 被 The Hook 弃掉的紫封牌 | 已确认 | blind.lua:482、SE:400、card.lua:2254 | 照样生成塔罗牌，需要空槽位，牌未失效 |
| 5 | The Arm 何时降级 | 已确认 | SE:614、SE:640、blind.lua:550 | 计分之前降 1 级，当手就用降级后的数值。最低降到 1 级 |
| 6 | 失效的牌 | 已补充 | MF:522、card.lua:4064、blind.lua:626 | 仍参与牌型判断；失效的万能牌只算原花色。另外，万能牌会被任意一个花色 Boss 判为失效；石头牌不会被花色 Boss 和 The Plant 判为失效 |
| 7 | The Pillar 怎么算“打出过” | 已补充 | SE:481、SE:266、blind.lua:634 | 陪打的牌也算。标记在打败 Boss 后清除。失效判定在盲注开始时做，本回合里新打出的牌不会当场失效。复制牌（Death、Cryptid）会连标记一起复制 |
| 8 | 红封的范围 | 已确认 | SE:669、SE:813、SE:192、card.lua:984、card.lua:1068 | 计分牌、手里的钢铁牌、回合结束的黄金牌都重复一次。幸运牌每次触发重新判定。玻璃牌只判定一次（SE:961） |
| 9 | 利息按哪个时刻的钱算 | 已确认 | SE:222、SE:1191 | 黄金牌的钱先到账。盲注奖金和剩余出牌的钱不计入利息基数 |
| 10 | The Ox 的“最常用牌型” | 已修正 | SE:129、blind.lua:560 | 只在**打败 Boss 时**更新，整个底注不变；从未更新过时是 High Card。次数相同时，取遍历顺序里**最后**一个（原版比较用的变量没有更新，牌型大小不起作用），遍历顺序见第 19 条。触发时在计分前把资金设为 0，负数也会变成 0；当手计分得到的钱之后才到账 |
| 11 | The Tooth 能否把钱扣成负数 | 已确认 | blind.lua:497 | 能。每张打出的牌扣 $1，陪打的也算 |
| 12 | Boss 怎么抽 | 已确认 | CE:2338 | 在可用的 Boss 里只留出现次数最少的，按名称排序后均匀抽。被重掷掉的算出现过。第八底注第一次重掷必定换成另一个终局 Boss；用 Retcon 再重掷，两个次数相同，重新各 50% |
| 13 | Hieroglyph 和 Petroglyph 减底注后 | 已修正 | card.lua:1957、CE:191、blind.lua:107、SE:111 | 底注立即减 1，之后开始的盲注按新底注算目标分（底注 0 及以下是 100 基数）。已经抽好的 Boss 和两个标签不变。一局因此多打一轮三个盲注。**已经到底注 8 才买（包括打败底注 7 的 Boss 之后那个商店），已抽出的终局 Boss 会跟着留在底注 7，打败它不算赢，底注 8 还要再打一次终局 Boss** |
| 14 | 商店和槽位里已有的牌 | 已确认 | card.lua:350、card.lua:4742、CE:1987 | 只要同名的牌还存在就不会再出现，范围包括商店、槽位、同一个包里已生成的牌，以及正在使用、还没消失的那张。The Fool 和蓝封指定了具体的牌，不受限制 |
| 15 | Telescope 在次数相同时选哪个 | 已确认 | card.lua:1737、globals.lua:487 | 选牌型更大的，和 The Ox 的规则不同。一手都没打过时按普通方式抽 |
| 16 | 标签何时生效 | 已补充 | BC:2773、game.lua:3094、game.lua:3162、game.lua:3215、tag.lua:117 | 与预期一致。补充：Coupon 只免单卡和卡包的初始货，不免优惠券和重置后的牌；同一个商店里 Coupon、D6 各只生效一个，多的留到下个商店；D6 让重置从 $0 起、每次仍加 $1；Investment 在打败 Boss 的结算时给 $25，不计入利息基数 |
| 17 | 优惠券解锁 | 已确认 | CE:1988 | 没解锁的不会出现；二级券还要求先买一级券。原版驱动按全部解锁处理 |
| 18 | 开局参数 | 已确认 | MF:1868、`tables/challenge.json` | 与预期一致，小丑槽位是 0 |
| 19 | 用到 `pairs` 遍历的地方 | 已修正 | SE:131、UI:1511 | 只有两处影响结果：The Ox 的平局，和 Orbital 标签的候选牌型顺序。两处遍历的都是牌型表。详见下文 |
| 20 | 牌组被删光后何时判负 | 已确认 | game.lua:3056、SE:92 | 下一个盲注抽不到牌时。中间的商店仍可补牌 |
| 21 | 优惠券何时生效 | 已确认 | card.lua:1880 | 买下立即生效。打折会当场改掉商店里已有牌的价格和槽位里牌的卖价；重置降价会改当前重置价格；Hone 只影响之后生成的牌 |
| 22 | 买 Overstock 时补几张 | 已确认 | CE:1097 | 所有空格一起补满 |
| 23 | 新买的游戏牌放在牌库哪里 | 已确认 | BC:2427、BC:2224、cardarea.lua:34 | 牌库底。从标准包拿的也一样 |

## 计分

顺序固定，每一步都是双精度浮点运算，先后次序会影响最后一位。

| 步骤 | 源码位置 | 结论 |
|---|---|---|
| 1. 出牌时 | SE:488、blind.lua:464 | The Tooth 每张牌扣 $1。The Hook 从剩下的手牌里抽最多 2 张弃掉，用 `hook` 流，每张前进一次；候选牌按创建序号排 |
| 2. 判断牌型 | MF:376、SE:540 | 石头牌没有点数和花色。同花和顺子必须正好 5 张。A 可以当 1 也可以当 14，不能绕回 |
| 3. 计分牌 | SE:583 | 组成牌型的牌，加上所有石头牌，从左到右计分。High Card 只算点数最大的一张；全是石头牌时也是 High Card |
| 4. Boss 判定 | SE:614、blind.lua:519 | The Psychic 不足 5 张、The Eye 重复牌型、The Mouth 换牌型：得 0 分，之后的步骤全部跳过。The Arm 在这里降级，The Ox 在这里清空资金 |
| 5. 基础值 | SE:640、CE:464 | 筹码和倍率按当前等级算 |
| 6. The Flint | blind.lua:510 | 基础筹码和基础倍率各自减半，四舍五入，倍率最低为 1 |
| 7. 每张计分牌 | SE:704、CE:580 | 失效的牌跳过。否则依次：加筹码，加倍率，给钱，乘倍率（玻璃），再算版本。红封让整套再来一次 |
| 8. 幸运牌 | card.lua:984、card.lua:1068 | 每次触发先抽 `lucky_mult`（小于 1/5 时 +20 倍率），再抽 `lucky_money`（小于 1/15 时 +$20）。金封 $3 |
| 9. 手里的牌 | SE:813、card.lua:1011 | 从左到右，没失效的钢铁牌乘 1.5，带红封再乘一次 |
| 10. Observatory | card.lua:2295 | 槽位里每张对应牌型的星球牌乘 1.5，在手牌之后 |
| 11. 玻璃牌 | SE:961 | 每张没失效的计分玻璃牌抽一次 `glass`，小于 1/4 就碎。不受红封影响 |
| 12. 得分 | SE:1049 | 筹码乘倍率，向下取整 |

## 第 19 条：牌型表的遍历顺序

- 游戏自带的 `lua51.dll` 是 **LuaJIT 2.0.5**，顺序固定，两次独立启动结果相同，记在 `tables/hand_pairs_order.json`。
- Linux 上的 LuaJIT 2.1 **每次启动顺序都不同**。原版驱动必须把这两处改成游戏的顺序，否则同一种子会跑出不同结果。
- 模拟器写死 `hand_pairs_order.json` 的顺序。
- 未验证：中途退出再读档，牌型表会重建，顺序可能改变。真机抽查时每局要一次打完。
- 随机流的 `%.13f` 舍入在两个版本里没有差异：同一个 100 万次测试在游戏的 DLL 上也零差异（`tests/test_rng.py`）。

## PLAN 里没写、但会影响结果的行为

| 事项 | 源码位置 | 结论 |
|---|---|---|
| 幻灵牌进不了槽位 | CE:2082 的各调用处 | 这个模式里幻灵牌只从卡包来，选中就立即使用。槽位里只会有塔罗牌和星球牌 |
| Familiar、Grim、Incantation、Immolate、Sigil、Ouija | card.lua:1570 | 要求手上至少有 2 张牌，否则不能用 |
| 牌组 0 张时开塔罗包或幻灵包 | BC:2132 | 确实不能跳过。包里没有可直接用的牌时会卡死。模拟器允许跳过，见 DIVERGENCES.md |
| Cerulean Bell 与消耗牌 | cardarea.lua:187、cardarea.lua:201 | 被强制选中的牌取消不了，所以用需要选牌的塔罗牌时，**目标也必须包含它**。只选 1 张的塔罗牌只能用在它身上 |
| Fool、Emperor、High Priestess | card.lua:1550 | 从槽位使用时，槽位满也可以（自己先腾出一格）；从商店或卡包使用时需要空位 |
| Illusion | UI:766 到 UI:795 | 40% 带强化；另有 20% 带版本，其中闪箔 50%、镭射 35%、多彩 15%。**不会带蜡封。** 买下后每生成一张单卡都会让 `illusion` 流前进，即使那张是塔罗牌 |
| Hone、Glow Up | CE:2055、card.lua:1761 | 对标准包生效，对 Illusion 的版本不生效 |
| The Psychic、The Eye 的不合规出牌 | SE:574、blind.lua:519 | 合法，得 0 分。这手仍计入牌型次数；玻璃牌不会碎，金封不给钱，The Tooth 照样扣钱 |
| The Serpent | SE:363 | 打出或弃掉第一次之后，每次固定抽 3 张，不看手牌上限 |
| The Fish | blind.lua:494、blind.lua:602 | 只有出牌之后补的牌背面朝下，弃牌之后补的正常 |
| 选牌时手牌为空、牌库有牌 | game.lua:2546 | 自动再抽一次牌，不需要玩家动作 |
| 出牌后分数已够 | game.lua:3196 | 直接结束回合，不再抽牌 |
| Orbital 标签的牌型 | UI:1509 | 进入选盲注界面时按底注和盲注位置各抽一次并记住，Boss 位置也会消耗一次随机流；降底注后沿用旧结果 |
| 优惠券刷新 | SE:263 | 打败 Boss 时用新底注抽下一张，每底注一张 |
| 卖价 | card.lua:382 | 现价的一半向下取整，最低 $1 |

## 随机流

名称末尾的 `N` 是当时的底注。抽到不可用的牌时，改用 `<名称>_resample2`、`_resample3` 依次重抽。

| 用途 | 名称 |
|---|---|
| 洗牌：开局、领钱、回合开始 | `shuffle`、`cashoutN`、`nrN` |
| Boss、标签、Orbital 牌型 | `boss`、`TagN`、`orbital` |
| 优惠券：普通、Voucher 标签 | `VoucherN`、`Voucher_fromtag` |
| 商店单卡：类别、塔罗、星球 | `cdtN`、`TarotshoN`、`PlanetshoN` |
| 商店游戏牌：牌面、强化、Illusion | `frontshoN`、`EnhancedshoN`、`illusion` |
| 商店卡包 | `shop_packN` |
| 塔罗包、Omen Globe 判定、换成的幻灵牌 | `Tarotar1N`、`omen_globe`、`Spectralar2N` |
| 星球包、幻灵包 | `Planetpl1N`、`SpectralspeN` |
| 标准包：是否强化、强化、牌面、版本、蜡封、蜡封种类 | `stdsetN`、`EnhancedstaN`、`frontstaN`、`standard_editionN`、`stdsealN`、`stdsealtypeN` |
| 紫封、Emperor、High Priestess | `Tarot8baN`、`TarotempN`、`PlanetpriN` |
| Aura、Sigil、Ouija、Immolate | `aura`、`sigil`、`ouija`、`immolate` |
| Familiar、Grim、Incantation | `random_destroy`、`familiar_create`、`grim_create`、`incantation_create`、`spe_card` |
| 幸运牌倍率、幸运牌钱、玻璃牌 | `lucky_mult`、`lucky_money`、`glass` |
| The Hook、The Wheel、Cerulean Bell | `hook`、`wheel`、`cerulean_bell` |
| 只和小丑有关，模拟器可以不算 | `idolN`、`mailN`、`ancN`、`casN` |

从一组牌里随机选时，原版先按牌的创建顺序排序（MF:253），所以模拟器要给每张牌记一个递增的创建序号。
