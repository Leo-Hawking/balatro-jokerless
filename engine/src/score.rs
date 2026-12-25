//! 出一手牌：牌型判断、计分、Boss 的影响。步骤编号见 docs/MECHANICS.md 的 Scoring 一节。

use crate::card::{Card, Edition, Suit};
use crate::rng::Rng;
use crate::rules::*;

/// 幸运牌的两个概率写在原版代码里（card.lua:984、card.lua:1068），不在表里
const LUCKY_MULT_CHANCE: f64 = 1.0 / 5.0;
const LUCKY_MONEY_CHANCE: f64 = 1.0 / 15.0;
/// card.lua:1071
const GOLD_SEAL_DOLLARS: f64 = 3.0;

/// 各牌型的等级，下标是 HandKind
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Levels(pub [u32; HandKind::ALL.len()]);
impl Default for Levels {
    fn default() -> Self {
        Self([1; HandKind::ALL.len()])
    }
}
impl Levels {
    /// 当前等级的基础筹码和倍率
    pub fn base(&self, hand: HandKind) -> (f64, f64) {
        let (i, steps) = (hand as usize, self.0[hand as usize] as f64 - 1.0);
        (
            (HAND_S_CHIPS[i] + HAND_L_CHIPS[i] * steps).max(0.0),
            (HAND_S_MULT[i] + HAND_L_MULT[i] * steps).max(1.0),
        )
    }
}

/// 当前盲注，以及和出牌有关的记录
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlindState {
    pub blind: Blind,
    /// The Eye：本回合出过的牌型，第 n 位对应 HandKind 的第 n 个
    pub eye_used: u16,
    /// The Mouth：本回合锁定的牌型
    pub mouth_hand: Option<HandKind>,
}
impl BlindState {
    pub fn new(blind: Blind) -> Self {
        Self { blind, eye_used: 0, mouth_hand: None }
    }
    /// 这手牌能不能得分（blind.lua:519）；能的话记下牌型
    fn allow(&mut self, hand: HandKind, cards: usize) -> bool {
        if cards < BLIND_MIN_CARDS[self.blind as usize] {
            return false;
        }
        match self.blind {
            Blind::TheEye => {
                let bit = 1 << hand as u16;
                let fresh = self.eye_used & bit == 0;
                self.eye_used |= bit;
                fresh
            }
            Blind::TheMouth => *self.mouth_hand.get_or_insert(hand) == hand,
            _ => true,
        }
    }
}

/// 判断牌型，返回牌型和计分牌的位置（第 n 位是第 n 张）。最多 5 张，不能为空
pub fn poker_hand(cards: &[Card]) -> (HandKind, u8) {
    assert!((1..=5).contains(&cards.len()), "一手牌是 1 到 5 张");
    let mut count = [0u8; 15];
    let mut stones = 0u8;
    for (i, c) in cards.iter().enumerate() {
        if c.is_stone() { stones |= 1 << i } else { count[c.rank as usize] += 1 }
    }
    let full = cards.len() == 5;
    let flush = full && Suit::ALL.iter().any(|&s| cards.iter().all(|c| c.flushes_as(s)));
    let straight = full && is_straight(&count);

    // 恰好有 n 张的最大点数
    let top = |n: u8| (2..=14).rev().find(|&r| count[r] == n);
    let (five, four, three, pair) = (top(5), top(4), top(3), top(2));
    let second_pair = pair.and_then(|p| (2..p).rev().find(|&r| count[r] == 2));

    let positions = |rank: Option<usize>| {
        let mut mask = 0u8;
        for (i, c) in cards.iter().enumerate() {
            if !c.is_stone() && Some(c.rank as usize) == rank {
                mask |= 1 << i;
            }
        }
        mask
    };
    let all = (1u8 << cards.len()) - 1;
    use HandKind::*;
    let (hand, scoring) = if five.is_some() {
        (if flush { FlushFive } else { FiveOfAKind }, all)
    } else if flush && three.is_some() && pair.is_some() {
        (FlushHouse, all)
    } else if flush && straight {
        (StraightFlush, all)
    } else if four.is_some() {
        (FourOfAKind, positions(four))
    } else if three.is_some() && pair.is_some() {
        (FullHouse, all)
    } else if flush {
        (Flush, all)
    } else if straight {
        (Straight, all)
    } else if three.is_some() {
        (ThreeOfAKind, positions(three))
    } else if second_pair.is_some() {
        (TwoPair, positions(pair) | positions(second_pair))
    } else if pair.is_some() {
        (Pair, positions(pair))
    } else {
        // 没有对子时点数互不相同，不会出现平局
        (HighCard, positions(top(1)))
    };
    (hand, scoring | stones)
}

/// 5 张点数互不相同且相连；A 可以当 1
fn is_straight(count: &[u8; 15]) -> bool {
    let mut ranks = 0u16;
    for (r, &n) in count.iter().enumerate() {
        if n > 0 {
            ranks |= 1 << r;
        }
    }
    ranks |= ranks >> 14 << 1; // A 同时放到 1
    (1..=10).any(|low| ranks >> low & 0b11111 == 0b11111)
}

/// The Hook：从剩下的手牌里选最多 2 张弃掉，返回它们的位置（步骤 1）
pub fn hook_discards(held: &[Card], rng: &mut impl Rng) -> Vec<usize> {
    let mut order: Vec<usize> = (0..held.len()).collect();
    order.sort_by_key(|&i| held[i].id);
    let mut out: Vec<usize> =
        (0..held.len().min(2)).map(|_| order.remove(rng.pick("hook", order.len()) - 1)).collect();
    out.sort();
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    pub hand: HandKind,
    /// 被 Boss 判为不得分时，筹码和倍率都是 0
    pub chips: f64,
    pub mult: f64,
    /// 碎掉的玻璃牌位置
    pub shattered: u8,
}
impl Score {
    /// 步骤 12
    pub fn total(&self) -> f64 {
        (self.chips * self.mult).floor()
    }
}

/// 出一手牌时会被改动的部分
pub struct Table<'a> {
    pub levels: &'a mut Levels,
    pub blind: &'a mut BlindState,
    pub dollars: &'a mut i64,
}

/// 给一手牌计分。`played` 从左到右；`held` 是 The Hook 弃牌之后剩下的手牌；
/// `observatory` 是槽位里的星球牌，没买 Observatory 时传空。
pub fn score(
    played: &[Card],
    held: &[Card],
    observatory: &[Planet],
    most_played: HandKind,
    table: Table,
    rng: &mut impl Rng,
) -> Score {
    let Table { levels, blind, dollars } = table;
    if blind.blind == Blind::TheTooth {
        *dollars -= played.len() as i64;
    }
    let (hand, scoring) = poker_hand(played);
    if !blind.allow(hand, played.len()) {
        return Score { hand, chips: 0.0, mult: 0.0, shattered: 0 };
    }
    let level = &mut levels.0[hand as usize];
    match blind.blind {
        Blind::TheArm if *level > 1 => *level -= 1,
        Blind::TheOx if hand == most_played => *dollars = 0,
        _ => {}
    }

    let (mut chips, mut mult) = levels.base(hand);
    if blind.blind == Blind::TheFlint {
        mult = (mult * 0.5 + 0.5).floor().max(1.0);
        chips = (chips * 0.5 + 0.5).floor().max(0.0);
    }

    let active = || (0..played.len()).filter(|i| scoring >> i & 1 == 1).filter(|&i| !played[i].debuffed);
    for i in active() {
        let card = &played[i];
        for _ in 0..triggers(card) {
            trigger(card, &mut chips, &mut mult, dollars, rng);
        }
    }
    for card in held.iter().filter(|c| !c.debuffed && c.is(Enhancement::Steel)) {
        for _ in 0..triggers(card) {
            mult *= ENHANCEMENT_HELD_X_MULT[Enhancement::Steel as usize];
        }
    }
    for _ in observatory.iter().filter(|&&p| PLANET_HAND[p as usize] == hand) {
        mult *= OBSERVATORY_X_MULT;
    }

    let mut shattered = 0;
    for i in active().filter(|&i| played[i].is(Enhancement::Glass)) {
        if rng.roll("glass") < 1.0 / ENHANCEMENT_EXTRA[Enhancement::Glass as usize] {
            shattered |= 1 << i;
        }
    }
    Score { hand, chips, mult, shattered }
}

/// 让倍率最高的出牌顺序（PLAN 6.4 节），返回原位置。
/// 一张计分牌把倍率 m 变成 a*m + b，按 b/(a-1) 从大到小排；a = 1 的放最左，相同时保持原顺序。
/// 幸运牌的 +20 按期望值算。背面朝下的牌放最左，不让顺序透露牌面。
pub fn play_order(cards: &[Card]) -> Vec<usize> {
    let weight = |c: &Card| {
        if c.face_down || c.debuffed {
            return f64::INFINITY;
        }
        let (mut a, mut b) = (1.0, 0.0);
        for _ in 0..triggers(c) {
            if let Some(e) = c.enhancement {
                let chance = if e == Enhancement::Lucky { LUCKY_MULT_CHANCE } else { 1.0 };
                b += ENHANCEMENT_MULT[e as usize] * chance;
                a *= ENHANCEMENT_X_MULT[e as usize];
                b *= ENHANCEMENT_X_MULT[e as usize];
            }
            match c.edition {
                Some(Edition::Holo) => b += HOLO_MULT,
                Some(Edition::Polychrome) => {
                    a *= POLYCHROME_X_MULT;
                    b *= POLYCHROME_X_MULT;
                }
                _ => {}
            }
        }
        if a > 1.0 { b / (a - 1.0) } else { f64::INFINITY }
    };
    let mut order: Vec<usize> = (0..cards.len()).collect();
    order.sort_by(|&x, &y| weight(&cards[y]).total_cmp(&weight(&cards[x])));
    order
}

/// 红封多触发一次
fn triggers(card: &Card) -> usize {
    if card.seal == Some(Seal::Red) { 2 } else { 1 }
}

/// 一张计分牌触发一次（步骤 7、8）
fn trigger(card: &Card, chips: &mut f64, mult: &mut f64, dollars: &mut i64, rng: &mut impl Rng) {
    if !card.is_stone() {
        *chips += RANK_CHIPS[card.rank as usize];
    }
    let mut money = if card.seal == Some(Seal::Gold) { GOLD_SEAL_DOLLARS } else { 0.0 };
    if let Some(e) = card.enhancement {
        let i = e as usize;
        *chips += ENHANCEMENT_BONUS[i];
        if e != Enhancement::Lucky {
            *mult += ENHANCEMENT_MULT[i];
        } else {
            if rng.roll("lucky_mult") < LUCKY_MULT_CHANCE {
                *mult += ENHANCEMENT_MULT[i];
            }
            if rng.roll("lucky_money") < LUCKY_MONEY_CHANCE {
                money += ENHANCEMENT_DOLLARS[i];
            }
        }
        *mult *= ENHANCEMENT_X_MULT[i];
    }
    *dollars += money as i64;
    match card.edition {
        Some(Edition::Foil) => *chips += FOIL_CHIPS,
        Some(Edition::Holo) => *mult += HOLO_MULT,
        Some(Edition::Polychrome) => *mult *= POLYCHROME_X_MULT,
        None => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Streams;

    /// "SA HK" → 牌
    fn cards(text: &str) -> Vec<Card> {
        text.split_whitespace()
            .enumerate()
            .map(|(i, t)| {
                let suit = Suit::ALL["SHCD".find(&t[..1]).unwrap()];
                Card::new(i as u32, suit, "23456789TJQKA".find(&t[1..]).unwrap() as u8 + 2)
            })
            .collect()
    }

    #[test]
    fn hands() {
        use HandKind::*;
        for (text, hand, scoring) in [
            ("SA SA SA SA SA", FlushFive, 0b11111),
            ("SA SA SA SK SK", FlushHouse, 0b11111),
            ("SA HA SA SA SA", FiveOfAKind, 0b11111),
            ("SA SK SQ SJ ST", StraightFlush, 0b11111),
            ("SA HA D2 SA SA", FourOfAKind, 0b11011),
            ("SA HA D2 SA S2", FullHouse, 0b11111),
            ("SA S2 S3 S4 S9", Flush, 0b11111),
            ("SA H2 S3 S4 S5", Straight, 0b11111),
            ("SQ HK SA S2 S3", HighCard, 0b00100), // 不能绕回
            ("SA HA D2 SA S3", ThreeOfAKind, 0b01011),
            ("SA HA D2 S9 H2", TwoPair, 0b10111),
            ("S3 HA D2 S9 H2", Pair, 0b10100),
            ("SA SK SQ SJ", HighCard, 0b0001), // 不满 5 张
        ] {
            assert_eq!(poker_hand(&cards(text)), (hand, scoring), "{text}");
        }
    }

    /// 与原版驱动的一次输出相同：对子 2 级，玻璃、幸运、石头、红封钢铁、Observatory
    #[test]
    fn combined_example() {
        let mut played = cards("SA HA H3");
        played[0] = Card { enhancement: Some(Enhancement::Glass), edition: Some(Edition::Foil), seal: Some(Seal::Red), ..played[0] };
        played[1] = Card { enhancement: Some(Enhancement::Lucky), edition: Some(Edition::Polychrome), seal: Some(Seal::Gold), ..played[1] };
        played[2].enhancement = Some(Enhancement::Stone);
        let mut held = cards("HK");
        held[0] = Card { enhancement: Some(Enhancement::Steel), seal: Some(Seal::Red), ..held[0] };
        let (mut levels, mut blind, mut dollars) = (Levels::default(), BlindState::new(Blind::TheHook), 10);
        levels.0[HandKind::Pair as usize] = 2;
        let table = Table { levels: &mut levels, blind: &mut blind, dollars: &mut dollars };
        let s = score(&played, &held, &[Planet::Mercury], HandKind::HighCard, table, &mut Streams::new("AAA"));
        assert_eq!((s.hand, s.chips, s.mult, s.total(), s.shattered), (HandKind::Pair, 208.0, 60.75, 12636.0, 0));
        assert_eq!(dollars, 13);
    }
}
