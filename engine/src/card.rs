//! 游戏牌，以及 Boss 让哪些牌失效。

use crate::rules::{BLIND_FACE, BLIND_SUIT, Blind, Enhancement, Seal};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Suit {
    Spades,
    Hearts,
    Clubs,
    Diamonds,
}
impl Suit {
    pub const ALL: [Self; 4] = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];
}

/// 负片版本只给小丑和消耗牌，游戏牌没有
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Edition {
    Foil,
    Holo,
    Polychrome,
}
impl Edition {
    pub const ALL: [Self; 3] = [Edition::Foil, Edition::Holo, Edition::Polychrome];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Card {
    /// 创建序号。随机选牌前按它排序
    pub id: u32,
    pub suit: Suit,
    /// 2 到 14，14 是 A
    pub rank: u8,
    pub enhancement: Option<Enhancement>,
    pub edition: Option<Edition>,
    pub seal: Option<Seal>,
    /// 本底注打出过，The Pillar 会用到
    pub played_this_ante: bool,
    pub debuffed: bool,
}

impl Card {
    pub fn new(id: u32, suit: Suit, rank: u8) -> Self {
        Self {
            id,
            suit,
            rank,
            enhancement: None,
            edition: None,
            seal: None,
            played_this_ante: false,
            debuffed: false,
        }
    }
    pub fn is(&self, e: Enhancement) -> bool {
        self.enhancement == Some(e)
    }
    /// 没有点数和花色
    pub fn is_stone(&self) -> bool {
        self.is(Enhancement::Stone)
    }
    /// 判断同花时算不算这个花色。失效的万能牌只算原花色
    pub fn flushes_as(&self, suit: Suit) -> bool {
        !self.is_stone() && (self.suit == suit || (self.is(Enhancement::Wild) && !self.debuffed))
    }
    /// 盲注开始时、牌被改动时，重新判断是否失效（blind.lua:624）
    pub fn update_debuff(&mut self, blind: Blind) {
        let i = blind as usize;
        let suit = BLIND_SUIT[i]
            .is_some_and(|s| !self.is_stone() && (self.is(Enhancement::Wild) || self.suit == s));
        let face = BLIND_FACE[i] && !self.is_stone() && (11..=13).contains(&self.rank);
        self.debuffed = suit
            || face
            || (blind == Blind::ThePillar && self.played_this_ante)
            || blind == Blind::VerdantLeaf;
    }
}
