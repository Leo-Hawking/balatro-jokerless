"""逐条回答那份报告用到的算法：成对相减、奖励折算、要试多少次、逐步重放的账本。"""

import numpy as np

from training.studies import answers
from training.reporting import report_answers
from training.reporting.charts import lines


def test_cube_keeps_position_boss_and_arm():
    who = np.array([(p, i, 3 + i, b, k) for p in range(1) for i in range(2) for b in range(3) for k in range(2)])
    x, rows = answers.cube({"who": who}, np.arange(12))
    assert x.shape == (2, 3, 2) and x[1, 2, 1] == 11 and rows.tolist() == [[0, 3], [0, 4]]


def test_gap_pairs_before_measuring_the_error():
    a = np.random.default_rng(0).random(400)
    mean, error = answers.gap(a + 0.1 - a)  # 两种做法各打一遍，运气完全一样，差就没有误差
    assert abs(mean - 0.1) < 1e-9 and error < 1e-9


def test_worth_counts_only_bosses():
    assert answers.worth([0, 1, 2]).tolist() == [0, 0, 0]  # 只打过小盲、大盲，一分没有
    assert abs(answers.worth([24])[0] - 1) < 1e-3 and answers.worth([3])[0] < answers.worth([6])[0] - answers.worth([3])[0]


def test_last_ante_reader_averages_the_redraws_first(monkeypatch):
    # 一个局面重抽两次，另一个也是；打的过了一半，跳的全过。每个局面先平均，再算差
    who = np.array([(t, i, 8, 0, k) for t in range(3) for i in (7, 7, 9, 9) for k in range(2)])
    z = {"who": who, "stage": np.tile([24, 24, 23, 24, 24, 24, 23, 24], 3), "kinds": np.array(["bl_final_vessel"])}
    monkeypatch.setattr(answers, "load", {"late": z}.get)
    play, skip, (more, error), n = answers.last_skip()["杂耍标签", "大盲"]["全部"]
    assert (play, skip, more, n) == (0.5, 1.0, 0.5, 2) and error == 0


def test_need_grows_as_the_difference_shrinks():
    assert report_answers.need(0.61, 0.73) < report_answers.need(0.70, 0.74) and report_answers.need(0.5, 0.6) == 380


def test_lines_can_drop_the_names_at_the_ends():
    draw = lambda tail: lines([1, 2], [("甲", [0, 1], "--s1"), ("乙", [0, 1], "--s3")], 0, 1, (0, 1), [1, 2], lambda v, tip=False: str(v), str, "图", tail=tail)
    assert 'class="n"' in draw(True) and 'class="n"' not in draw(False)
