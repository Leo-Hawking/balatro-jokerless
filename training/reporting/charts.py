"""报告用的网页零件：几种 SVG 图、表格、提示框。不依赖画图库，一个文件就能打开，深浅两种底色都能看。

系列色按固定的次序用，相邻的几个已用色觉差异检查过；浅底上对比不够的几种，旁边一定有字。每张图都配一张折叠的数据表。
"""

import json
from html import escape

CSS = """
@font-face{font-family:Quote;src:local("Microsoft YaHei"),local("PingFang SC"),local("Noto Sans CJK SC"),local("Noto Sans SC");unicode-range:U+2018-201D}
:root{color-scheme:light;--page:#f9f9f9;--card:#fff;--ink:#191919;--soft:#666;--grid:#e7e7e7;--axis:#c2c2c2;--line:rgba(11,11,11,.10);--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s7:#6a4ce2;--s8:#ec4647;--s0:#a3a3a3;--wash:#f1f5fb}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme=light])){color-scheme:dark;--page:#0b0b0b;--card:#191919;--ink:#efefef;--soft:#9c9c9c;--grid:#303030;--axis:#474747;--line:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s7:#9887ef;--s8:#eb6263;--s0:#7d7d7d;--wash:#1b232e}}
:root[data-theme=dark]{color-scheme:dark;--page:#0b0b0b;--card:#191919;--ink:#efefef;--soft:#9c9c9c;--grid:#303030;--axis:#474747;--line:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s7:#9887ef;--s8:#eb6263;--s0:#7d7d7d;--wash:#1b232e}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.75 Quote,"Segoe UI",system-ui,-apple-system,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif}
main{max-width:920px;margin:0 auto;padding:40px 20px 80px}
h1{font-size:30px;line-height:1.3;margin:0 0 6px}
h2{font-size:22px;margin:52px 0 12px;padding-top:20px;border-top:1px solid var(--line)}
h3{font-size:17px;margin:30px 0 8px}
p,ul,ol{margin:10px 0}li{margin:5px 0}
.sub{color:var(--soft);margin:0 0 24px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:22px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile b{display:block;font-size:28px;font-weight:600;line-height:1.3}.tile span{color:var(--soft);font-size:14px;line-height:1.5;display:block}
figure{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:20px 0;padding:18px 18px 12px}
figcaption{font-weight:600;margin-bottom:2px}figure .note{color:var(--soft);font-size:14px;margin:0 0 10px;line-height:1.6}
svg{display:block;width:100%;height:auto;overflow:visible}
@media (max-width:700px){.plot{overflow-x:auto;padding:8px 0 0 10px}.plot svg{width:640px}}
svg text{fill:var(--soft);font-size:13px}svg text.v{fill:var(--ink);font-weight:600}svg text.n{fill:var(--ink)}
.hit{fill:transparent;outline:none}.hot{outline:none}.hot:hover .mark,.hot:focus-visible .mark{filter:brightness(1.12)}.hot .hair{opacity:0}.hot:hover .hair,.hot:focus-visible .hair{opacity:1}
.legend{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:14px;color:var(--soft);margin:4px 0 8px}.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}.legend i.dot{border-radius:50%}.legend i.bar{height:3px;width:18px;vertical-align:4px}
.wide{overflow-x:auto;margin:14px 0}
table{border-collapse:collapse;font-size:14px;line-height:1.5;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;text-align:right;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--soft);font-weight:600;white-space:nowrap}th:first-child,td:first-child{text-align:left}.text td,.text th{text-align:left}.text td:first-child{min-width:8.5em}@media (max-width:700px){.text td:not(:first-child){min-width:12em}}.wide:not(.text) td{white-space:nowrap}
.toc{columns:2;column-gap:32px;padding:14px 18px 14px 38px;background:var(--card);border:1px solid var(--line);border-radius:10px;font-size:15px}.toc li{margin:2px 0;break-inside:avoid}.toc a{color:var(--ink);text-decoration-color:var(--axis)}@media (max-width:600px){.toc{columns:1}}
details{margin:10px 0}summary{cursor:pointer;color:var(--soft);font-size:14px}
code{font:13px/1.6 ui-monospace,Consolas,Menlo,monospace;background:var(--wash);padding:1px 5px;border-radius:4px}pre{background:var(--wash);padding:12px 14px;border-radius:8px;overflow-x:auto}pre code{background:none;padding:0}
#tip{position:fixed;pointer-events:none;background:var(--card);border:1px solid var(--axis);border-radius:8px;padding:8px 11px;font-size:13px;line-height:1.6;box-shadow:0 4px 16px rgba(0,0,0,.16);opacity:0;z-index:9;max-width:320px}
#tip .t{color:var(--soft)}#tip i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:7px;vertical-align:4px}#tip b{margin-right:7px}
@media print{details{display:block}figure{break-inside:avoid}}
"""

JS = """
const tip=document.getElementById('tip');
function show(el,x,y){const d=JSON.parse(el.dataset.tip);tip.replaceChildren();
 const t=document.createElement('div');t.className='t';t.textContent=d[0];tip.append(t);
 for(const [value,label,color] of d.slice(1)){const r=document.createElement('div');
  if(color){const k=document.createElement('i');k.style.background='var('+color+')';r.append(k)}
  const b=document.createElement('b');b.textContent=value;r.append(b,document.createTextNode(label));tip.append(r)}
 const w=tip.offsetWidth,h=tip.offsetHeight;tip.style.left=Math.max(8,Math.min(innerWidth-w-8,x+14))+'px';tip.style.top=(y+h+20>innerHeight?y-h-12:y+14)+'px';tip.style.opacity=1}
for(const el of document.querySelectorAll('[data-tip]')){
 el.addEventListener('pointermove',e=>show(el,e.clientX,e.clientY));el.addEventListener('pointerleave',()=>tip.style.opacity=0);
 el.addEventListener('focus',()=>{const r=el.getBoundingClientRect();show(el,r.left+r.width/2,r.top+r.height/2)});el.addEventListener('blur',()=>tip.style.opacity=0)}
"""


def page(title, body):
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{CSS}</style></head>
<body><main>
{body}
</main><div id="tip" role="status"></div><script>{JS}</script></body></html>
"""


def table(head, rows, text=False):
    """单元格里可以有标签，调用处负责转义。text 时全部左对齐。"""
    cells = lambda tag, xs: "".join(f"<{tag}>{x}</{tag}>" for x in xs)
    body = "".join(f"<tr>{cells('td', r)}</tr>" for r in rows)
    return f'<div class="wide{" text" * text}"><table><thead><tr>{cells("th", head)}</tr></thead><tbody>{body}</tbody></table></div>'


def fold(title, inner):
    return f"<details><summary>{title}</summary>{inner}</details>"


def tiles(items):
    return '<div class="tiles">' + "".join(f'<div class="tile"><span>{name}</span><b>{value}</b><span>{note}</span></div>' for name, value, note in items) + "</div>"


def legend(items, shape=""):
    return '<div class="legend">' + "".join(f'<span><i class="{shape}" style="background:var({color})"></i>{name}</span>' for name, color in items) + "</div>"


def figure(title, note, svg, data="", key=""):
    return f'<figure><figcaption>{title}</figcaption><p class="note">{note}</p>{key}<div class="plot">{svg}</div>{fold("数据表", data) if data else ""}</figure>'


def _hot(tip, inner):
    return f"<g class=\"hot\" tabindex=\"0\" data-tip='{escape(json.dumps(tip, ensure_ascii=False), quote=True)}'>{inner}</g>"


def _svg(w, h, inner, label):
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label, quote=True)}">{inner}</svg>'


def _bar(x, y, w, h, color):
    """横条：左端贴基线是方的，右端 4 像素圆角。"""
    r = min(4, w)
    return f'<path class="mark" fill="var({color})" d="M{x:.1f},{y}h{w - r:.1f}a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f}v{h - 2 * r:.1f}a{r:.1f},{r:.1f} 0 0 1 -{r:.1f},{r:.1f}h-{w - r:.1f}z"/>'


def bars(rows, top, fmt, label, left=170, width=860, step=34, tick=None):
    """横条图。rows: (名字, 值, 颜色, 提示行)。"""
    x, h = lambda v: left + v / top * (width - left - 70), step * len(rows) + 24
    out = [f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="0" y2="{h - 22}" stroke="var(--grid)"/><text x="{x(t):.1f}" y="{h - 6}" text-anchor="middle">{fmt(t)}</text>' for t in tick or ()]
    for i, (name, v, color, tip) in enumerate(rows):
        y = i * step + 8
        out.append(_hot([name, *tip], f'<rect class="hit" x="0" y="{y - 8}" width="{width}" height="{step}"/>{_bar(left, y, max(x(v) - left, 1), 18, color)}'
                        f'<text class="n" x="{left - 10}" y="{y + 14}" text-anchor="end">{escape(name)}</text><text class="v" x="{x(v) + 8:.1f}" y="{y + 14}">{fmt(v)}</text>'))  # fmt: skip
    out.append(f'<line x1="{left}" x2="{left}" y1="0" y2="{h - 22}" stroke="var(--axis)"/>')
    return _svg(width, h, "".join(out), label)


def dots(rows, low, high, tick, fmt, label, left=190, width=860, step=40, mark=None):
    """点图。rows: (名字, [(值, 颜色, 样子)], (下限, 上限, 颜色) 或 None, 提示行)，样子是 False 大点、True 小点、"bar" 竖条。mark: (值, 名字) 画一条参考虚线。"""
    x, h, head = lambda v: left + (v - low) / (high - low) * (width - left - 60), step * len(rows) + 26, 22 if mark else 0
    out = [f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{head}" y2="{head + h - 24}" stroke="var(--grid)"/><text x="{x(t):.1f}" y="{head + h - 6}" text-anchor="middle">{fmt(t)}</text>' for t in tick]
    if mark:
        out.append(f'<line x1="{x(mark[0]):.1f}" x2="{x(mark[0]):.1f}" y1="{head - 4}" y2="{head + h - 24}" stroke="var(--soft)" stroke-width="1.5" stroke-dasharray="6 4"/><text x="{x(mark[0]):.1f}" y="12" text-anchor="middle">{escape(mark[1])}</text>')
    for i, (name, points, span, tip) in enumerate(rows):
        y = head + i * step + step / 2
        inner = f'<rect class="hit" x="0" y="{y - step / 2}" width="{width}" height="{step}"/><text class="n" x="{left - 14}" y="{y + 5}" text-anchor="end">{escape(name)}</text>'
        if span:
            inner += f'<line x1="{x(span[0]):.1f}" x2="{x(span[1]):.1f}" y1="{y}" y2="{y}" stroke="var({span[2]})" stroke-width="2" stroke-linecap="round"/>'
        for v, color, small in points:
            if small == "bar":
                inner += f'<rect class="mark" x="{x(v) - 3:.1f}" y="{y - 11}" width="6" height="22" rx="2" fill="var({color})" stroke="var(--card)"/>'
                continue
            inner += f'<circle class="mark" cx="{x(v):.1f}" cy="{y}" r="{3 if small else 6}" fill="var({color})" stroke="var(--card)" stroke-width="{1 if small else 2}"/>'
        out.append(_hot([name, *tip], inner))
    return _svg(width, h + head, "".join(out), label)


def twin(rows, spans, rates, heads, fmt, label, left=80, width=860, step=27):
    """两栏共用一列名字：左栏是带区间的点，右栏是比例的横条。rows: (名字, 值, 下限, 上限, 比例, 颜色, 提示行)；spans、rates 是两栏的刻度。"""
    mid, top, h = 480, 26, step * len(rows)
    x = lambda v: left + 10 + (v - spans[0]) / (spans[-1] - spans[0]) * (mid - left - 60)
    z = lambda v: mid + v / rates[-1] * (width - mid - 50)
    out = [f'<text x="{x(spans[0]):.1f}" y="12">{escape(heads[0])}</text><text x="{mid}" y="12">{escape(heads[1])}</text>']
    for at, ticks, write in ((x, spans, fmt[0]), (z, rates, fmt[1])):
        out += [f'<line x1="{at(t):.1f}" x2="{at(t):.1f}" y1="{top}" y2="{top + h}" stroke="var({"--grid" if t else "--axis"})"/><text x="{at(t):.1f}" y="{top + h + 18}" text-anchor="middle">{write(t)}</text>' for t in ticks]
    for i, (name, v, low, high, rate, color, tip) in enumerate(rows):
        y = top + step * (i + 0.5)
        out.append(_hot([name, *tip], f'<rect class="hit" x="0" y="{y - step / 2}" width="{width}" height="{step}"/><text class="n" x="{left - 4}" y="{y + 5}" text-anchor="end">{escape(name)}</text>'
                        f'<line x1="{x(low):.1f}" x2="{x(high):.1f}" y1="{y}" y2="{y}" stroke="var({color})" stroke-width="2" stroke-linecap="round"/><circle class="mark" cx="{x(v):.1f}" cy="{y}" r="5" fill="var({color})" stroke="var(--card)" stroke-width="2"/>'
                        f'{_bar(mid, y - 8, max(z(rate) - mid, 1), 16, color)}<text class="v" x="{z(rate) + 8:.1f}" y="{y + 5}">{fmt[1](rate)}</text>'))  # fmt: skip
    return _svg(width, top + h + 24, "".join(out), label)


def lines(xs, series, low, high, tick, xtick, fmt, xfmt, label, left=52, width=860, height=320, mark=None, note="", right=110, tail=True):
    """折线图。series: [(名字, 值, 颜色)]，悬停时一次列出全部系列。tick、xtick 是纵轴和横轴的刻度。mark: (值, 名字) 画一条参考虚线。tail 是在线的末端写名字，几条线末端挤在一起时关掉，只留图例。"""
    bottom = 44
    x, y = (lambda v: left + (v - xs[0]) / (xs[-1] - xs[0]) * (width - left - right)), (lambda v: 10 + (high - v) / (high - low) * (height - bottom - 10))
    out = [f'<line x1="{left}" x2="{width - right}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="var(--grid)"/><text x="{left - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{fmt(t)}</text>' for t in tick]
    out += [f'<text x="{x(v):.1f}" y="{height - bottom + 20}" text-anchor="middle">{xfmt(v)}</text>' for v in xtick]
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 4}" text-anchor="middle">{escape(note)}</text>')
    if mark:
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{y(mark[0]):.1f}" y2="{y(mark[0]):.1f}" stroke="var(--soft)" stroke-width="1.5" stroke-dasharray="6 4"/><text x="{width - right - 4}" y="{y(mark[0]) + 17:.1f}" text-anchor="end">{escape(mark[1])}</text>')
    ends = sorted((y(v[-1]), name) for name, v, _ in series)
    place = {name: h for h, name in ends}
    for (_, above), (_, name) in zip(ends, ends[1:]):  # 挨得太近的往下让，让过的也算
        place[name] = max(place[name], place[above] + 17)
    for name, v, color in series:
        path = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in zip(xs, v))
        out.append(f'<polyline points="{path}" fill="none" stroke="var({color})" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/><circle cx="{x(xs[-1]):.1f}" cy="{y(v[-1]):.1f}" r="4" fill="var({color})" stroke="var(--card)" stroke-width="2"/>')
        if tail:
            out.append(f'<text class="n" x="{x(xs[-1]) + 10:.1f}" y="{place[name] + 5:.1f}">{escape(name)}</text>')
    half = (x(xs[1]) - x(xs[0])) / 2
    for i, v in enumerate(xs):
        tip = [f"{note} {xfmt(v)}", *([fmt(s[i], True), name, color] for name, s, color in series)]
        out.append(_hot(tip, f'<rect class="hit" x="{x(v) - half:.1f}" y="0" width="{2 * half:.1f}" height="{height - bottom}"/><line class="hair" x1="{x(v):.1f}" x2="{x(v):.1f}" y1="10" y2="{height - bottom}" stroke="var(--axis)"/>'))
    return _svg(width, height, "".join(out), label)


def columns(groups, series, top, tick, fmt, label, left=44, width=860, height=300, unit=""):
    """分组柱状图。groups: 横轴名字；series: [(名字, 值, 颜色)]，没有的值写 None，那根柱子空着。"""
    bottom, y = 30, lambda v: 22 + (top - v) / top * (height - 30 - 22)
    slot, thick = (width - left) / len(groups), 24
    out = [f'<line x1="{left}" x2="{width}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="var({"--grid" if t else "--axis"})"/><text x="{left - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{fmt(t)}</text>' for t in tick]
    out.append(f'<text x="{left - 8}" y="10" text-anchor="end">{escape(unit)}</text>')
    for i, group in enumerate(groups):
        mid, inner = left + slot * (i + 0.5), ""
        for j, (_, v, color) in enumerate(series):
            if v[i] is None:
                continue
            a, h = mid + (j - len(series) / 2) * (thick + 2) + 1, y(0) - y(v[i])
            r, text = min(4, h), fmt(v[i])
            aside = max(0, (9.5 * len(text) - thick) / 2) * ((j == len(series) - 1) - (j == 0))  # 数字比柱子宽时往外让，免得和旁边的数字叠在一起
            inner += f'<path class="mark" fill="var({color})" d="M{a:.1f},{y(0):.1f}v-{h - r:.1f}a{r:.1f},{r:.1f} 0 0 1 {r:.1f},-{r:.1f}h{thick - 2 * r:.1f}a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f}v{h - r:.1f}z"/><text class="v" x="{a + thick / 2 + aside:.1f}" y="{y(v[i]) - 6:.1f}" text-anchor="middle">{text}</text>'
        out.append(_hot([group, *([fmt(v[i]), name, color] for name, v, color in series if v[i] is not None)], f'<rect class="hit" x="{mid - slot / 2:.1f}" y="0" width="{slot:.1f}" height="{height - bottom}"/>{inner}'))
        out.append(f'<text class="n" x="{mid:.1f}" y="{height - 8}" text-anchor="middle">{escape(group)}</text>')
    return _svg(width, height, "".join(out), label)


def stack(rows, parts, label, left=170, width=860, step=36, top=1.0, fmt=lambda v: f"{v:.0%}", total=None):
    """一条分成几段的横条。rows: (名字, [每段多长], 提示行)；parts: [(名字, 颜色, 上面的字用什么颜色)]，颜色是任意 CSS 颜色。放得下的段把数写在上面。
    平时每段是几成，一条加起来 100%；给了 top 就按这个数画满，长短也能比，total 是写在末尾的合计怎么写。"""
    out, long = [], width - left - (70 if total else 4)
    for i, (name, shares, tip) in enumerate(rows):
        y, x, inner = i * step + 6, left, f'<text class="n" x="{left - 10}" y="{i * step + 24}" text-anchor="end">{escape(name)}</text>'
        for v, (_, color, ink) in zip(shares, parts):
            w = max(v / top * long - 2, 0)
            inner += f'<rect class="mark" x="{x:.1f}" y="{y}" width="{w:.1f}" height="24" rx="3" fill="{color}"/>'
            if w > 34:
                inner += f'<text x="{x + w / 2:.1f}" y="{y + 17}" text-anchor="middle" style="fill:{ink}">{fmt(v)}</text>'
            x += v / top * long
        if total:
            inner += f'<text class="v" x="{x + 6:.1f}" y="{y + 17}">{total(sum(shares))}</text>'
        out.append(_hot([name, *([fmt(v), part[0]] for v, part in zip(shares, parts)), *tip], f'<rect class="hit" x="0" y="{i * step}" width="{width}" height="{step}"/>{inner}'))
    return _svg(width, step * len(rows) + 4, "".join(out), label)


def diagram(boxes, arrows, notes, height, label, width=860):
    """方框和箭头。boxes: (x, y, 宽, 高, 标题, 各行说明, 颜色)，颜色只用在左边的竖条上；arrows: (起点, 途经…, 终点)，每个点是 (x, y)，箭头画在终点；notes: (x, y, 箭头旁边的字)。"""
    out = ['<defs><marker id="tip-end" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="var(--soft)"/></marker></defs>']
    for points in arrows:
        out.append(f'<polyline points="{" ".join(f"{x},{y}" for x, y in points)}" fill="none" stroke="var(--soft)" stroke-width="1.5" stroke-linejoin="round" marker-end="url(#tip-end)"/>')
    out += [f'<text x="{x}" y="{y}">{escape(text)}</text>' for x, y, text in notes]
    for x, y, w, h, title, rows, color in boxes:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="var(--wash)" stroke="var(--line)"/><path d="M{x + 3},{y + 10}v{h - 20}" stroke="var({color})" stroke-width="3" stroke-linecap="round"/>')
        out.append(f'<text class="v" x="{x + 14}" y="{y + 22}">{escape(title)}</text>' + "".join(f'<text x="{x + 14}" y="{y + 42 + 18 * i}">{escape(r)}</text>' for i, r in enumerate(rows)))
    return _svg(width, height, "".join(out), label)
