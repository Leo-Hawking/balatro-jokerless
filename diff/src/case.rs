//! Generates random hands to score and lets the simulator score them.

use balatro_engine::card::{Card, Edition, Suit};
use balatro_engine::rng::{Fast, Rng, Streams};
use balatro_engine::rules::{Blind, Enhancement, HandKind, Planet, Seal};
use balatro_engine::score::{BlindState, Levels, Table, hook_discards, score};

/// The random streams that scoring uses
pub const STREAMS: [&str; 4] = ["hook", "lucky_mult", "lucky_money", "glass"];

#[derive(Clone, Debug)]
pub struct Case {
    pub seed: String,
    pub blind: BlindState,
    pub dollars: i64,
    pub most_played: HandKind,
    pub observatory: bool,
    pub levels: Levels,
    pub planets: Vec<Planet>,
    pub played: Vec<Card>,
    pub held: Vec<Card>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub hand: HandKind,
    pub chips: f64,
    pub mult: f64,
    pub total: f64,
    pub dollars: i64,
    /// Level of this hand type after scoring
    pub level: u32,
    pub hooked: Vec<usize>,
    pub shattered: Vec<usize>,
    pub streams: [Option<f64>; 4],
}

pub struct Gen(pub Fast);
impl Gen {
    pub fn below(&mut self, n: usize) -> usize {
        self.0.pick("", n) - 1
    }
    pub fn chance(&mut self, p: f64) -> bool {
        self.0.roll("") < p
    }
    pub fn one<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len())]
    }
    /// A random card from the given ranks and suits; half of the cards are plain
    pub fn card(&mut self, id: u32, ranks: &[u8], suits: &[Suit]) -> Card {
        let mut c = Card::new(id, self.one(suits), self.one(ranks));
        if self.chance(0.6) {
            c.enhancement = self.chance(0.8).then(|| self.one(&Enhancement::ALL));
            c.edition = self.chance(0.6).then(|| self.one(&Edition::ALL));
            c.seal = self.chance(0.6).then(|| self.one(&Seal::ALL));
        }
        c.played_this_ante = self.chance(0.3);
        c
    }
}

/// `blind` comes from the caller, so that many hands in a row can share it
pub fn random_case(seed: u64, blind: Blind) -> Case {
    let mut g = Gen(Fast(seed));
    let name: String = (0..8).map(|_| g.one(b"123456789ABCDEFGHIJKLMNPQRSTUVWXYZ") as char).collect();

    // fully random cards are mostly high cards and pairs, so ranks and suits are often limited to make better hands common too
    let ranks: Vec<u8> = match g.below(5) {
        0 => (2..=14).collect(),
        1 => vec![2 + g.below(13) as u8],
        2 => (0..2).map(|_| 2 + g.below(13) as u8).collect(),
        3 => (0..3).map(|_| 2 + g.below(13) as u8).collect(),
        _ => vec![], // straights are handled below
    };
    let suits = if g.chance(0.4) { vec![g.one(&Suit::ALL)] } else { Suit::ALL.to_vec() };
    let count = if g.chance(0.6) { 5 } else { 1 + g.below(5) };
    let low = 1 + g.below(11) as u8; // a straight starting at 11 or higher would wrap around, which does not count
    let mut order: Vec<u8> = (low..low + 5).map(|r| if r == 1 { 14 } else if r > 14 { r - 13 } else { r }).collect();
    g.0.shuffle(&mut order, "");

    let held_count = g.below(9);
    let mut ids: Vec<u32> = (1..=(count + held_count) as u32).collect();
    g.0.shuffle(&mut ids, "");
    let mut cards: Vec<Card> = (0..count)
        .map(|i| if ranks.is_empty() { g.card(ids[i], &order[i..=i], &suits) } else { g.card(ids[i], &ranks, &suits) })
        .collect();
    let every: Vec<u8> = (2..=14).collect();
    cards.extend((count..count + held_count).map(|i| {
        let mut c = g.card(ids[i], &every, &Suit::ALL);
        if g.chance(0.3) {
            c.enhancement = Some(Enhancement::Steel);
        }
        c
    }));
    for c in &mut cards {
        c.update_debuff(blind);
    }
    let held = cards.split_off(count);

    let mut state = BlindState::new(blind);
    if blind == Blind::TheEye {
        state.eye_used = g.below(1 << HandKind::ALL.len()) as u16;
    }
    if blind == Blind::TheMouth && g.chance(0.7) {
        state.mouth_hand = Some(g.one(&HandKind::ALL));
    }
    let max_level = [1, 3, 30][g.below(3)];
    Case {
        seed: name,
        blind: state,
        dollars: g.below(120) as i64 - 20,
        most_played: g.one(&HandKind::ALL),
        observatory: g.chance(0.5),
        levels: Levels(std::array::from_fn(|_| 1 + g.below(max_level) as u32)),
        planets: (0..g.below(4)).map(|_| g.one(&Planet::ALL)).collect(),
        played: cards,
        held,
    }
}

impl Case {
    pub fn run(&self) -> Outcome {
        let (mut levels, mut blind, mut dollars) = (self.levels, self.blind, self.dollars);
        let mut rng = Streams::new(&self.seed);
        let hooked = if blind.blind == Blind::TheHook { hook_discards(&self.held, &mut rng) } else { vec![] };
        let held: Vec<Card> =
            self.held.iter().enumerate().filter(|(i, _)| !hooked.contains(i)).map(|(_, c)| *c).collect();
        let planets: &[Planet] = if self.observatory { &self.planets } else { &[] };
        let table = Table { levels: &mut levels, blind: &mut blind, dollars: &mut dollars };
        let s = score(&self.played, &held, planets, self.most_played, table, &mut rng);
        Outcome {
            hand: s.hand,
            chips: s.chips,
            mult: s.mult,
            total: s.total(),
            dollars,
            level: levels.0[s.hand as usize],
            hooked,
            shattered: (0..self.played.len()).filter(|i| s.shattered >> i & 1 == 1).collect(),
            streams: STREAMS.map(|k| rng.state(k)),
        }
    }
}
