//! Consumables, tags, and what shops and packs contain.

use crate::card::{Card, Edition};
use crate::rules::*;

/// A consumable. The order of the first three groups must not change, index() relies on it
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Consumable {
    Tarot(Tarot),
    Planet(Planet),
    Spectral(Spectral),
}
impl Consumable {
    pub const COUNT: usize = Tarot::ALL.len() + Planet::ALL.len() + Spectral::ALL.len();
    /// 0 to COUNT-1
    pub fn index(self) -> usize {
        match self {
            Self::Tarot(t) => t as usize,
            Self::Planet(p) => Tarot::ALL.len() + p as usize,
            Self::Spectral(s) => Tarot::ALL.len() + Planet::ALL.len() + s as usize,
        }
    }
    pub fn all() -> impl Iterator<Item = Self> {
        let tarots = Tarot::ALL.into_iter().map(Self::Tarot);
        tarots.chain(Planet::ALL.into_iter().map(Self::Planet)).chain(Spectral::ALL.into_iter().map(Self::Spectral))
    }
    pub fn key(self) -> &'static str {
        match self {
            Self::Tarot(t) => t.key(),
            Self::Planet(p) => p.key(),
            Self::Spectral(s) => s.key(),
        }
    }
    /// Least and most cards to select; (0, 0) means no selection
    pub fn targets(self) -> (usize, usize) {
        match self {
            Self::Tarot(t) => TAROT_TARGETS[t as usize],
            Self::Planet(p) => PLANET_TARGETS[p as usize],
            Self::Spectral(s) => SPECTRAL_TARGETS[s as usize],
        }
    }
    fn base_cost(self) -> f64 {
        match self {
            Self::Tarot(t) => TAROT_COST[t as usize],
            Self::Planet(p) => PLANET_COST[p as usize],
            Self::Spectral(s) => SPECTRAL_COST[s as usize],
        }
    }
}

/// A single card in the shop or in a pack
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    Card(Card),
    Consumable(Consumable),
}
impl Item {
    /// Price after discounts (card.lua:369), without Coupon Tags
    pub fn cost(&self, discount: f64) -> i64 {
        match self {
            Item::Consumable(c) => price(c.base_cost(), discount),
            Item::Card(c) => {
                let extra = match c.edition {
                    None => 0.0,
                    Some(Edition::Foil) => 2.0,
                    Some(Edition::Holo) => 3.0,
                    Some(Edition::Polychrome) => 5.0,
                };
                price(1.0 + extra, discount) // playing cards have no price of their own and count as $1
            }
        }
    }
}
pub fn price(base: f64, discount: f64) -> i64 {
    ((base + 0.5) * (100.0 - discount) / 100.0).floor().max(1.0) as i64
}
/// The selling price is based on the current, discounted price
pub fn sell_price(c: Consumable, discount: f64) -> i64 {
    (Item::Consumable(c).cost(discount) / 2).max(1)
}

/// Something on offer in the shop; `free` marks a Coupon Tag
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offer<T> {
    pub item: T,
    pub free: bool,
}
impl<T> Offer<T> {
    pub fn new(item: T) -> Self {
        Self { item, free: false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tag {
    pub kind: TagKind,
    /// The hand type an Orbital Tag upgrades
    pub hand: Option<HandKind>,
}
