//! 暗牌可能是哪张（MECHANICS 的 What is visible）。
//!
//! 玩家随时能把手牌按点数或者按花色重排（cardarea.lua:577），背面朝下的牌也跟着排。
//! 所以两种排法里，暗牌夹在哪些明牌之间、暗牌之间谁先谁后，都是公开的。这里只用这些，不看暗牌本身。

use crate::card::Card;

/// 一张牌的样子：花色 × 13 + 点数 - 2，共 52 种；石头牌看不出花色点数，单算一种
pub const STONE: usize = 52;
pub const KINDS: usize = 53;
/// 暗牌可能是哪些样子，一种一位
pub type Could = u64;
pub const ANY: Could = (1 << KINDS) - 1;
/// J、Q、K。The Mark 只遮这些
pub const FACES: Could = {
    let (mut all, mut suit) = (0, 0);
    while suit < 4 {
        all |= 0b111 << (suit * 13 + 9);
        suit += 1;
    }
    all
};

pub fn kind(c: &Card) -> usize {
    if c.is_stone() { STONE } else { c.suit as usize * 13 + c.rank as usize - 2 }
}
/// 按点数排时的先后，越小越靠前。同点数按花色，`Suit` 的定义顺序就是原版的先后，石头牌最后
fn by_rank(kind: usize) -> usize {
    if kind == STONE { STONE } else { (12 - kind % 13) * 4 + kind / 13 }
}
/// 按花色排时的先后
fn by_suit(kind: usize) -> usize {
    if kind == STONE { STONE } else { kind / 13 * 13 + 12 - kind % 13 }
}

/// 看过两种排法后，收窄每张暗牌的可能。`hand` 里两张牌只比先后，和牌在手里的位置无关
pub fn narrow(hand: &mut [Card]) {
    for i in 0..hand.len() {
        if !hand[i].hidden {
            continue;
        }
        let mut could = hand[i].could;
        for seen in hand.iter().filter(|c| !c.hidden) {
            for (suits_first, place) in [(false, by_rank as fn(usize) -> usize), (true, by_suit)] {
                let ahead = hand[i].sorts_before(seen, suits_first);
                let at = place(kind(seen));
                let fits = |k: usize| if ahead { place(k) <= at } else { place(k) >= at };
                could &= (0..KINDS).filter(|&k| fits(k)).fold(0, |all, k| all | 1 << k);
            }
        }
        hand[i].could = could;
    }
}

/// 手里的暗牌，按点数排好时的先后。样子相同的不分先后，照手里的顺序
pub fn hidden(hand: &[Card]) -> Vec<usize> {
    let mut at: Vec<usize> = (0..hand.len()).filter(|&i| hand[i].hidden).collect();
    at.sort_by_key(|&i| by_rank(kind(&hand[i])));
    at
}

/// 手里的暗牌一共有多少种可能，每种可能是一组没见到的牌，机会均等
pub struct Guess<'a> {
    /// 没见到的牌各有几张
    count: [u32; KINDS],
    /// 每张暗牌可能是什么，按点数排好
    could: Vec<Could>,
    /// 按花色排时依次是第几张
    suits: Vec<usize>,
    cases: Vec<Case>,
    pool: &'a [Card],
}

/// 最后几张是石头牌、其余各是什么花色。花色定下以后，点数的可能用动态规划数
struct Case {
    suits: Vec<u8>,
    stones: usize,
    ways: f64,
}

/// n 张里选 m 张
fn choose(n: u32, m: usize) -> f64 {
    (0..m as u32).map(|i| (n as f64 - i as f64).max(0.0) / (i + 1) as f64).product()
}

impl<'a> Guess<'a> {
    /// `pool` 是所有没见到的牌，要按公开的顺序排好；`hidden` 见上面的同名函数
    pub fn new(hand: &[Card], hidden: &[usize], pool: &'a [Card]) -> Self {
        let mut count = [0; KINDS];
        pool.iter().for_each(|c| count[kind(c)] += 1);
        let mut suits: Vec<usize> = (0..hidden.len()).collect();
        suits.sort_by_key(|&i| by_suit(kind(&hand[hidden[i]])));
        let mut out = Self { count, could: hidden.iter().map(|&i| hand[i].could).collect(), suits, cases: vec![], pool };
        for stones in 0..=hidden.len() {
            let n = hidden.len() - stones;
            // 石头牌在两种排法里都在最后
            if out.suits[n..].iter().any(|&i| i < n) || out.could[n..].iter().any(|c| c >> STONE & 1 == 0) {
                continue;
            }
            let ways = choose(count[STONE], stones);
            if ways > 0.0 {
                out.spread(&mut vec![0; n], 0, stones, ways);
            }
        }
        out
    }

    /// 沿着按花色排的顺序，依次定下每张的花色。花色只会往后换；下一张的点数排名反而更靠前时，一定已经换了花色
    fn spread(&mut self, suits: &mut Vec<u8>, at: usize, stones: usize, ways: f64) {
        if at == suits.len() {
            let ways = ways * self.table(suits).1[0][13];
            if ways > 0.0 {
                self.cases.push(Case { suits: suits.clone(), stones, ways });
            }
            return;
        }
        let i = self.suits[at];
        let least = match at {
            0 => 0,
            _ => suits[self.suits[at - 1]] + (i < self.suits[at - 1]) as u8,
        };
        for suit in least..4 {
            if self.could[i] >> (suit * 13) & 0x1fff != 0 {
                suits[i] = suit;
                self.spread(suits, at + 1, stones, ways);
            }
        }
    }

    /// 从第 i 张起连着 m 张都是同一种牌（牌组里有重复的牌），有几种选法
    fn runs(&self, suits: &[u8], i: usize, rank: usize) -> impl Iterator<Item = (usize, f64)> {
        let kind = suits[i] as usize * 13 + rank;
        let n = (i..suits.len()).take_while(|&j| suits[j] == suits[i] && self.could[j] >> kind & 1 == 1).count();
        (1..=n).map(move |m| (m, choose(self.count[kind], m))).take_while(|x| x.1 > 0.0)
    }

    /// 花色定下后数点数的可能。第一张表 [i][r]：第 i 张是点数 r，从它往后有几种；第二张表是对更小的点数求和
    fn table(&self, suits: &[u8]) -> (Vec<[f64; 13]>, Vec<[f64; 14]>) {
        let n = suits.len();
        let (mut at, mut below) = (vec![[0.0; 13]; n], vec![[0.0; 14]; n + 1]);
        below[n] = [1.0; 14];
        for i in (0..n).rev() {
            for rank in 0..13 {
                at[i][rank] = self.runs(suits, i, rank).map(|(m, ways)| ways * after(&at, &below, suits, i + m, rank)).sum();
                below[i][rank + 1] = below[i][rank] + at[i][rank];
            }
        }
        (at, below)
    }

    /// 全部可能排成一列，取从头数起 `place`（0 到 1）处的那一种。返回每张暗牌在 `pool` 里的下标；
    /// 同一种牌有好几张时，由 `which(几张)` 决定从哪一张开始取
    pub fn pick(&self, place: f64, mut which: impl FnMut(usize) -> usize) -> Vec<usize> {
        let mut left = place * self.cases.iter().map(|c| c.ways).sum::<f64>();
        let case = step(self.cases.iter().map(|c| (c, c.ways)), &mut left);
        left /= choose(self.count[STONE], case.stones);
        let suits = &case.suits;
        let (at, below) = self.table(suits);
        let (mut out, mut i, mut top) = (vec![], 0, 13);
        let mut take = |kind: usize, m: usize| {
            let same: Vec<usize> = (0..self.pool.len()).filter(|&j| self::kind(&self.pool[j]) == kind).collect();
            let first = which(same.len());
            out.extend((0..m).map(|j| same[(first + j) % same.len()]));
        };
        while i < suits.len() {
            // 点数从大到小；和前一张同点数时，花色要更靠后
            let ranks = (0..13).rev().filter(|&r| r < top || (r == top && suits[i] > suits[i - 1]));
            let rank = step(ranks.map(|r| (r, at[i][r])), &mut left);
            let runs = self.runs(suits, i, rank).map(|(m, ways)| ((m, ways), ways * after(&at, &below, suits, i + m, rank)));
            let (m, ways) = step(runs, &mut left);
            left /= ways;
            take(suits[i] as usize * 13 + rank, m);
            (i, top) = (i + m, rank);
        }
        if case.stones > 0 {
            take(STONE, case.stones);
        }
        out
    }
}

/// 前一张是点数 rank，从第 i 张往后有几种可能
fn after(at: &[[f64; 13]], below: &[[f64; 14]], suits: &[u8], i: usize, rank: usize) -> f64 {
    below[i][rank] + if i < suits.len() && suits[i] > suits[i - 1] { at[i][rank] } else { 0.0 }
}

/// 找出 `left` 落在哪一段里，并减去前面各段的长度
fn step<T>(parts: impl Iterator<Item = (T, f64)>, left: &mut f64) -> T {
    let mut last = None;
    for (x, long) in parts.filter(|p| p.1 > 0.0) {
        if *left < long {
            return x;
        }
        *left -= long;
        last = Some((x, long));
    }
    let (x, long) = last.expect("真实的那组牌总是可能的"); // 舍入误差让它刚好越过了最后一段
    *left = long * (1.0 - 1e-12);
    x
}
