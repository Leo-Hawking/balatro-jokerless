//! 游戏牌，以及 Boss 让哪些牌失效。

use crate::guess::Could;
use crate::rules::*;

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
    /// 刚创建时的花色，只影响手牌排序
    pub origin: Suit,
    /// 在手里背面朝下
    pub face_down: bool,
    /// 玩家不知道这是哪张牌。背面朝下抽到时开始，打出、被消耗牌改过或回合结束后公开；弃掉不公开
    pub hidden: bool,
    /// 暗牌：玩家从排序里能推出的可能，见 guess.rs。明牌是 0
    pub could: Could,
    /// Cerulean Bell 强制选中
    pub forced: bool,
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
            origin: suit,
            face_down: false,
            hidden: false,
            could: 0,
            forced: false,
        }
    }
    pub fn is(&self, e: Enhancement) -> bool {
        self.enhancement == Some(e)
    }
    /// 没有点数和花色
    pub fn is_stone(&self) -> bool {
        self.is(Enhancement::Stone)
    }
    /// 加强化。会清掉“本底注打出过”（card.lua:277 重建了整张能力表）
    pub fn enhance(&mut self, e: Enhancement) {
        self.enhancement = Some(e);
        self.played_this_ante = false;
    }
    pub fn is_face(&self) -> bool {
        !self.is_stone() && (11..=13).contains(&self.rank)
    }
    /// 手牌排序的值，从大到小（card.lua:950）。玩家能选按点数排还是按花色排
    fn sort_value(&self, suits_first: bool) -> f64 {
        let m = if self.is_stone() { -1000.0 } else if suits_first { 1000.0 } else { 1.0 };
        let (r, s, o) = (self.rank as usize, self.suit as usize, self.origin as usize);
        RANK_CHIPS[r] + SORT_SUIT[s] * m + SORT_ORIGIN[o] * 0.0001 * m + SORT_FACE[r]
    }
    /// 排在另一张牌前面。值相等时旧牌在前
    pub fn sorts_before(&self, other: &Card, suits_first: bool) -> bool {
        let at = |c: &Card| c.sort_value(suits_first);
        at(other).total_cmp(&at(self)).then(self.id.cmp(&other.id)).is_lt()
    }
    /// 玩家看到了这张牌
    pub fn reveal(&mut self) {
        self.hidden = false;
        self.could = 0;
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
        let face = BLIND_FACE[i] && self.is_face();
        self.debuffed = suit
            || face
            || (blind == Blind::ThePillar && self.played_this_ante)
            || blind == Blind::VerdantLeaf;
    }
}

/// 抽牌后手牌的排列顺序
pub fn sort_hand(cards: &mut [Card]) {
    cards.sort_by(|a, b| b.sort_value(false).total_cmp(&a.sort_value(false)).then(a.id.cmp(&b.id)));
}
