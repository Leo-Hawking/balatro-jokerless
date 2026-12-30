//! Playing a hand: which hand type it is, its score, and what the Boss does. For the step numbers see "Scoring" in docs/MECHANICS.md.

use crate::card::{Card, Edition, Suit};
use crate::rng::Rng;
use crate::rules::*;

/// Both Lucky Card chances are written in the original code (card.lua:984, card.lua:1068), not in the tables
const LUCKY_MULT_CHANCE: f64 = 1.0 / 5.0;
const LUCKY_MONEY_CHANCE: f64 = 1.0 / 15.0;
/// card.lua:1071
const GOLD_SEAL_DOLLARS: f64 = 3.0;

/// Level of each hand type, indexed by HandKind
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Levels(pub [u32; HandKind::ALL.len()]);
impl Default for Levels {
    fn default() -> Self {
        Self([1; HandKind::ALL.len()])
    }
}
impl Levels {
    /// Base chips and mult at the current level
    pub fn base(&self, hand: HandKind) -> (f64, f64) {
        let (i, steps) = (hand as usize, self.0[hand as usize] as f64 - 1.0);
        (
            (HAND_S_CHIPS[i] + HAND_L_CHIPS[i] * steps).max(0.0),
            (HAND_S_MULT[i] + HAND_L_MULT[i] * steps).max(1.0),
        )
    }
}

/// The current blind and what has to be remembered about hands played
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlindState {
    pub blind: Blind,
    /// The Eye: hand types already played this round; bit n stands for the n-th HandKind
    pub eye_used: u16,
    /// The Mouth: the hand type locked in this round
    pub mouth_hand: Option<HandKind>,
}
impl BlindState {
    pub fn new(blind: Blind) -> Self {
        Self { blind, eye_used: 0, mouth_hand: None }
    }
    /// Whether this hand may score (blind.lua:519); if so, its type is remembered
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

/// Finds the hand type and the scoring cards (bit n is the n-th card). At most 5 cards, never empty
pub fn poker_hand(cards: &[Card]) -> (HandKind, u8) {
    assert!((1..=5).contains(&cards.len()), "a hand has 1 to 5 cards");
    let mut count = [0u8; 15];
    let mut stones = 0u8;
    for (i, c) in cards.iter().enumerate() {
        if c.is_stone() { stones |= 1 << i } else { count[c.rank as usize] += 1 }
    }
    let full = cards.len() == 5;
    let flush = full && Suit::ALL.iter().any(|&s| cards.iter().all(|c| c.flushes_as(s)));
    let straight = full && is_straight(&count);

    // the highest rank held exactly n times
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
        // without a pair all ranks differ, so there are no ties
        (HighCard, positions(top(1)))
    };
    (hand, scoring | stones)
}

/// 5 different ranks in a row; the ace can also count as 1
fn is_straight(count: &[u8; 15]) -> bool {
    let mut ranks = 0u16;
    for (r, &n) in count.iter().enumerate() {
        if n > 0 {
            ranks |= 1 << r;
        }
    }
    ranks |= ranks >> 14 << 1; // the ace also counts as 1
    (1..=10).any(|low| ranks >> low & 0b11111 == 0b11111)
}

/// The Hook: picks up to 2 of the remaining cards to discard and returns their positions (step 1)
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
    /// If the Boss rules that the hand does not score, chips and mult are both 0
    pub chips: f64,
    pub mult: f64,
    /// Positions of the Glass Cards that broke
    pub shattered: u8,
}
impl Score {
    /// Step 12
    pub fn total(&self) -> f64 {
        (self.chips * self.mult).floor()
    }
}

/// What playing a hand can change
pub struct Table<'a> {
    pub levels: &'a mut Levels,
    pub blind: &'a mut BlindState,
    pub dollars: &'a mut i64,
}

/// Scores a hand. `played` goes from left to right; `held` is what is left in hand after The Hook has discarded;
/// `observatory` holds the planets in the slots, and is empty without the Observatory voucher.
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

/// The order of play with the highest mult (PLAN section 6.4), as original positions.
/// A scoring card turns mult m into a*m + b; sort by b/(a-1), largest first. Cards with a = 1 go to the left; equal cards keep their order.
/// The +20 of a Lucky Card counts with its expected value. Face-down cards go to the left, so the order does not give away what they are.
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

/// A Red Seal triggers the card once more
fn triggers(card: &Card) -> usize {
    if card.seal == Some(Seal::Red) { 2 } else { 1 }
}

/// One trigger of a scoring card (steps 7 and 8)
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

    /// "SA HK" → cards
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
            ("SQ HK SA S2 S3", HighCard, 0b00100), // no wrapping around
            ("SA HA D2 SA S3", ThreeOfAKind, 0b01011),
            ("SA HA D2 S9 H2", TwoPair, 0b10111),
            ("S3 HA D2 S9 H2", Pair, 0b10100),
            ("SA SK SQ SJ", HighCard, 0b0001), // fewer than 5 cards
        ] {
            assert_eq!(poker_hand(&cards(text)), (hand, scoring), "{text}");
        }
    }

    /// Same as one output of the original driver: a level-2 pair with Glass, Lucky, Stone, a Red Seal Steel Card and Observatory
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
