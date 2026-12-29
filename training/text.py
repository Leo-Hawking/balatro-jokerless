"""打印用的小东西：一张表格、一张牌怎么写。"""


def card(c):
    """一张牌的写法，失效的加括号。"""
    text = {11: "J", 12: "Q", 13: "K", 14: "A"}.get(c[1], str(c[1])) + dict(Spades="♠", Hearts="♥", Clubs="♣", Diamonds="♦")[c[0]]
    return f"({text})" if c[6] else text


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|---" + "|---:" * (len(head) - 1) + "|", *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]
