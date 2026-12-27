"""奖励结算（training-plan 03）。只看执行前的观察和这一步的事件，不改引擎的 reward。"""

import numpy as np
import torch


GOAL = {"ante": 1, **{f"ante{k}": k for k in range(2, 9)}}  # 任务 → 要打过第几底注的 Boss


def worths(curve, goal):
    """打过第 1 到第 goal 个底注的 Boss 各给多少分，合计是 1，所以曲线之间只比形状。
    last：只有最后一个底注给分；flat：一样多；line3：线性，每个底注比前一个多 3 份（1、4、7……）；exp1.5：每个底注是前一个的 1.5 倍。"""
    k = np.arange(goal, dtype=np.float32)
    if curve == "last":
        w = (k == goal - 1) * 1.0
    elif curve == "flat":
        w = np.ones(goal)
    elif curve.startswith("line"):
        w = 1 + float(curve[4:]) * k
    elif curve.startswith("exp"):
        w = float(curve[3:]) ** k
    else:
        raise ValueError(f"不认识的奖励曲线：{curve}")
    return (w / w.sum()).astype(np.float32)


def settle(task, pre, events, alpha=0.2):
    """返回（训练奖励，任务是否结束，是否打过了当前盲注）。

    small：单盲热身。过关 +1，另加本盲得分进度 α×(p1-p0)，过关或失败即止。
    ante、ante2 到 ante8：从第一底注连打到第几个底注。只有打过目标底注的 Boss 才给一次 1；中途过关既不加分也不结束。
    """
    last = events[-1][0] if events else ""  # 弃牌这一步可能什么都没发生
    cleared = last == "won" or any(e[0] == "blind_defeated" for e in events)
    if task == "small":
        # 过关后 chips 会清零，所以用执行前的累计分加上本步得分来算
        before, target = pre["chips"], pre["target"]
        after = before + sum(e[4] for e in events if e[0] == "hand_scored")
        return cleared + alpha * (min(after / target, 1) - min(before / target, 1)), cleared or last == "lost", cleared
    boss = cleared and pre["next_blind"] == "Boss" and pre["ante"] >= GOAL[task]
    return float(boss and pre["ante"] == GOAL[task]), boss or last == "lost", cleared


def gae(reward, value, end, last_value, lam=0.95, gamma=1.0):
    """各张量是 步数 × 局数。end=1 是真终局，不续接；采样在半途切断时用 last_value 续接。"""
    adv, acc, after = torch.zeros_like(reward), torch.zeros_like(last_value), last_value
    for t in reversed(range(len(reward))):
        go_on = 1 - end[t]
        acc = reward[t] + gamma * go_on * after - value[t] + gamma * lam * go_on * acc
        adv[t], after = acc, value[t]
    return adv
