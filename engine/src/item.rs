//! 消耗牌、标签，以及商店和卡包里的东西。

use crate::card::{Card, Edition};
use crate::rules::*;

/// 消耗牌。前三类顺序不能变，index() 依赖它
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Consumable {
    Tarot(Tarot),
    Planet(Planet),
    Spectral(Spectral),
}
impl Consumable {
    pub const COUNT: usize = Tarot::ALL.len() + Planet::ALL.len() + Spectral::ALL.len();
    /// 0 到 COUNT-1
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
    /// 选牌张数的下限和上限，(0, 0) 表示不用选牌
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

/// 商店单卡和卡包里的牌
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    Card(Card),
    Consumable(Consumable),
}
impl Item {
    /// 打折之后的价格（card.lua:369）。不考虑 Coupon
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
                price(1.0 + extra, discount) // 游戏牌没有写价格时按 $1
            }
        }
    }
}
pub fn price(base: f64, discount: f64) -> i64 {
    ((base + 0.5) * (100.0 - discount) / 100.0).floor().max(1.0) as i64
}
/// 卖价按打折后的现价算
pub fn sell_price(c: Consumable, discount: f64) -> i64 {
    (Item::Consumable(c).cost(discount) / 2).max(1)
}

/// 摆在商店里的东西；`free` 是 Coupon 标签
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
    /// Orbital 升级的牌型
    pub hand: Option<HandKind>,
}
