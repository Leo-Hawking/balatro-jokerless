"""根种子的划分（training-plan 08 的 V1）。

开局种子和 resample_hidden 的分支种子走同一个快速随机数，数值相同就会撞流，所以所有区间互不重叠。
"""

DIAGNOSTICS = range(0, 4096)  # 写计划时已经看过，只作回归，不算成绩
DEV = range(1_000_000, 1_004_096)  # 固定配对清单，各路线和基线都在这一份上比
DEV_PILOT = range(1_100_000, 1_102_048)  # 轮换清单，正式开跑前调学习率用
CONFIRM = range(1_200_000, 1_216_384)  # 新鲜 Dev，只给 confirm.py 确认选定的设置用一次
PROBE = range(1_310_000, 1_326_384)  # 量物品和商店规则值多少，只看差值，不算成绩
CONFIRM2 = range(1_400_000, 1_416_384)  # 新鲜 Dev，只给第二底注选定的设置确认一次
CONFIRM3 = range(1_500_000, 1_516_384)  # 新鲜 Dev，只给出牌和商店联合训练确认一次
CONFIRM4 = range(1_600_000, 1_632_768)  # 新鲜 Dev，只给塔罗牌训练确认一次，四个训练种子各打自己的四分之一
CONFIRM5 = range(1_700_000, 1_732_768)  # 新鲜 Dev，只给完整对局（目标第八底注）训练确认一次，用法同上
CONFIRM6 = range(1_800_000, 1_832_768)  # 新鲜 Dev，只给改造牌组这一阶段的正式训练确认一次，用法同上
TEST = range(2_000_000, 2_065_536)  # 封存，还没用过
CONFIRM7 = range(2_100_000, 2_116_384)  # 新鲜 Dev，只给打法条件、改造奖励和 Transformer 的正式训练确认一次。编号除以 4 的余数决定打哪四分之一
CONFIRM8 = range(2_120_000, 2_132_288)  # 新鲜 Dev，只给两种奖励曲线的正式训练确认一次，三次训练各打三分之一
CONFIRM9 = range(2_141_000, 2_159_432)  # 新鲜 Dev，只给“把投票教给一个网络、再接着练”确认一次：前 6,144 个比学生，后 12,288 个三次训练各打三分之一
CONFIRM10 = range(2_170_000, 2_188_432)  # 新鲜 Dev，只给流派、Boss 专项练习和合并确认一次，三次训练各打三分之一
CONFIRM11 = range(2_190_000, 2_206_384)  # 新鲜 Dev，只给“最后一家店别急着走”确认一次，用前 8,192 个，见 lastshop.more。后一半确认了第一版，见 rounds.py
CONFIRM12 = range(2_210_000, 2_218_192)  # 新鲜 Dev，只给最终版（只奖励通关、全部动作放开）确认一次，和它前一版成对地比
CONFIRM13 = range(2_220_000, 2_228_192)  # 新鲜 Dev，只给“只奖励通关”接着练到涨不动的版本确认一次，和它的起点成对地比。用 main 的代码考的
ANCHOR_ROOTS = range(10_000_000, 10_004_096)  # Train：G2 走到大盲、Boss 的练习入口
ANCHOR_ROOTS2 = range(10_100_000, 10_104_096)  # Train：学会第一底注的策略走到第二底注的练习入口

_BLOCK = 1 << 26


def train_root(init: int, i: int) -> int:
    """第 init 个初始化的第 i 个 Train 新开局。"""
    assert 0 <= i < _BLOCK
    return (1 << 32) + init * _BLOCK + i


def branch_seed(init: int, i: int) -> int:
    """恢复练习入口后重抽未知未来用的种子。"""
    assert 0 <= i < _BLOCK
    return (1 << 48) + init * _BLOCK + i


def dev_branch(i: int) -> int:
    """评估时恢复 Dev 入口用的分支种子，各策略共用同一串。"""
    assert 0 <= i < _BLOCK
    return (1 << 49) + i
