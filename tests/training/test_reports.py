"""报告的编号、导航条和目录页。"""

import re

import pytest

from training.reporting import reports
from training.reporting.charts import page


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(reports, "FOLDER", tmp_path)
    return tmp_path


def test_names_sort_in_the_order_they_were_written():
    names = [reports.name(r.key) for r in reports.REPORTS]
    assert names == sorted(names) and len(set(names)) == len(names) and reports.INDEX < names[0]
    assert not any(" " in reports.name(k) for r in reports.REPORTS for k in (r.key, *(x[0] for x in r.more)))
    when = [r.when for r in reports.REPORTS if r.when]
    assert when == sorted(when)


def test_saving_adds_one_bar_with_neighbours_and_lists_the_report(folder):
    for key in ("one", "two", "joint"):
        reports.save(key, page(key, f"<h1>{key}</h1>"))
    text = reports.path("two").read_text()
    links = re.findall(r'<a href="([^"]+)">', reports.MARK.search(text)[0])
    assert links == [reports.INDEX, reports.name("one"), reports.name("joint")] and len(reports.MARK.findall(text)) == 1
    index = (folder / reports.INDEX).read_text()
    assert [index.index(reports.name(k)) for k in ("one", "two", "joint")] == sorted(index.index(reports.name(k)) for k in ("one", "two", "joint"))
    assert reports.name("tarot") not in index  # 还没有的不列


def test_every_link_in_the_folder_leads_somewhere(folder):
    for r in reports.REPORTS:
        for key in (r.key, *(x[0] for x in r.more)):
            reports.save(key, page(r.title, "<h1>题目</h1>"))
    for f in folder.glob("*.html"):
        for link in re.findall(r'<a href="([^"#:]+\.html)"', f.read_text()):
            assert link.startswith("../") or (folder / link).exists(), (f.name, link)


def test_markdown_tables_and_lists():
    html = reports.from_markdown("# 大标题\n\n| 甲 | 乙 |\n|---|---|\n| 1 | **2** |\n\n- 一\n- 二\n\n### 小标题\n一段 `x<y`")
    assert "大标题" not in html and "<h3>小标题</h3>" in html and html.count("<li>") == 2 and "<b>2</b>" in html and "<code>x&lt;y</code>" in html
