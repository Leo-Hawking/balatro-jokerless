//! What a hidden card can be (MECHANICS, "What is visible").
//!
//! The player can sort the hand by rank or by suit at any time (cardarea.lua:577), and face-down cards are sorted along with the rest.
//! So in both orders it is public between which visible cards a hidden card lies, and which of two hidden cards comes first. Only this is used here, never the hidden card itself.

use crate::card::Card;

/// What a card looks like: suit × 13 + rank − 2, 52 kinds; a Stone Card shows neither suit nor rank and is a kind of its own
pub const STONE: usize = 52;
pub const KINDS: usize = 53;
/// The kinds a hidden card can be, one bit each
pub type Could = u64;
pub const ANY: Could = (1 << KINDS) - 1;
/// J, Q, K. The Mark hides only these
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
/// Place in the order by rank, smaller comes first. Equal ranks go by suit (`Suit` is defined in the original order), Stone Cards last
fn by_rank(kind: usize) -> usize {
    if kind == STONE { STONE } else { (12 - kind % 13) * 4 + kind / 13 }
}
/// Place in the order by suit
fn by_suit(kind: usize) -> usize {
    if kind == STONE { STONE } else { kind / 13 * 13 + 12 - kind % 13 }
}

/// Narrows what each hidden card can be after looking at both orders. Only the order of two cards counts, not where they lie in `hand`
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

/// The hidden cards in hand, in their order by rank. Cards that look alike have no order; they stay as in the hand
pub fn hidden(hand: &[Card]) -> Vec<usize> {
    let mut at: Vec<usize> = (0..hand.len()).filter(|&i| hand[i].hidden).collect();
    at.sort_by_key(|&i| by_rank(kind(&hand[i])));
    at
}

/// All possibilities for the hidden cards in hand. Each one is a set of unseen cards, all equally likely
pub struct Guess<'a> {
    /// How many unseen cards there are of each kind
    count: [u32; KINDS],
    /// What each hidden card can be, in order of rank
    could: Vec<Could>,
    /// Which card is next when sorted by suit
    suits: Vec<usize>,
    cases: Vec<Case>,
    pool: &'a [Card],
}

/// The last few are Stone Cards, and the suit of each other card. Once the suits are fixed, the possible ranks are counted by dynamic programming
struct Case {
    suits: Vec<u8>,
    stones: usize,
    ways: f64,
}

/// Ways to choose m out of n
fn choose(n: u32, m: usize) -> f64 {
    (0..m as u32).map(|i| (n as f64 - i as f64).max(0.0) / (i + 1) as f64).product()
}

impl<'a> Guess<'a> {
    /// `pool` holds every unseen card, sorted in a public order; for `hidden` see the function of that name above
    pub fn new(hand: &[Card], hidden: &[usize], pool: &'a [Card]) -> Self {
        let mut count = [0; KINDS];
        pool.iter().for_each(|c| count[kind(c)] += 1);
        let mut suits: Vec<usize> = (0..hidden.len()).collect();
        suits.sort_by_key(|&i| by_suit(kind(&hand[hidden[i]])));
        let mut out = Self { count, could: hidden.iter().map(|&i| hand[i].could).collect(), suits, cases: vec![], pool };
        for stones in 0..=hidden.len() {
            let n = hidden.len() - stones;
            // Stone Cards come last in both orders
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

    /// Fixes the suit of each card, one after the other in the order by suit. The suit only moves on; if the next card has an earlier place by rank, the suit must have changed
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

    /// Ways in which m cards in a row, starting at card i, are all the same kind (the deck can hold duplicates)
    fn runs(&self, suits: &[u8], i: usize, rank: usize) -> impl Iterator<Item = (usize, f64)> {
        let kind = suits[i] as usize * 13 + rank;
        let n = (i..suits.len()).take_while(|&j| suits[j] == suits[i] && self.could[j] >> kind & 1 == 1).count();
        (1..=n).map(move |m| (m, choose(self.count[kind], m))).take_while(|x| x.1 > 0.0)
    }

    /// Counts the possible ranks once the suits are fixed. First table [i][r]: card i has rank r, ways from there on; the second table sums over all lower ranks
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

    /// Lines up all possibilities and takes the one at `place` (0 to 1) from the front. Returns the index in `pool` for each hidden card;
    /// when there are several cards of the same kind, `which(how many)` says at which one to start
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
            // Ranks go from high to low; with the same rank as the card before, the suit must come later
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

/// Ways from card i on when the card before it has rank `rank`
fn after(at: &[[f64; 13]], below: &[[f64; 14]], suits: &[u8], i: usize, rank: usize) -> f64 {
    below[i][rank] + if i < suits.len() && suits[i] > suits[i - 1] { at[i][rank] } else { 0.0 }
}

/// Finds the part that `left` falls into and subtracts the lengths of the parts before it
fn step<T>(parts: impl Iterator<Item = (T, f64)>, left: &mut f64) -> T {
    let mut last = None;
    for (x, long) in parts.filter(|p| p.1 > 0.0) {
        if *left < long {
            return x;
        }
        *left -= long;
        last = Some((x, long));
    }
    let (x, long) = last.expect("the real set of cards is always possible"); // rounding pushed it just past the last part
    *left = long * (1.0 - 1e-12);
    x
}
