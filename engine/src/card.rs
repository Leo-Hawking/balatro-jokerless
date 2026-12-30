//! Playing cards, and which of them the Boss debuffs.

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

/// Negative exists only on Jokers and consumables, never on playing cards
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
    /// Creation number. Cards are sorted by it before a random pick
    pub id: u32,
    pub suit: Suit,
    /// 2 to 14, where 14 is the ace
    pub rank: u8,
    pub enhancement: Option<Enhancement>,
    pub edition: Option<Edition>,
    pub seal: Option<Seal>,
    /// Already played this Ante; The Pillar looks at this
    pub played_this_ante: bool,
    pub debuffed: bool,
    /// The suit the card was created with; only affects how the hand is sorted
    pub origin: Suit,
    /// Lies face down in the hand
    pub face_down: bool,
    /// The player does not know which card this is. Set when it is drawn face down; cleared when it is played, changed by a consumable, or when the round ends. Discarding does not reveal it
    pub hidden: bool,
    /// For a hidden card: what it can still be, as far as sorting the hand tells the player (see guess.rs). 0 for a known card
    pub could: Could,
    /// Must be selected because of Cerulean Bell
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
    /// Has neither rank nor suit
    pub fn is_stone(&self) -> bool {
        self.is(Enhancement::Stone)
    }
    /// Adds an enhancement. Also clears "already played this Ante" (card.lua:277 rebuilds the whole ability table)
    pub fn enhance(&mut self, e: Enhancement) {
        self.enhancement = Some(e);
        self.played_this_ante = false;
    }
    pub fn is_face(&self) -> bool {
        !self.is_stone() && (11..=13).contains(&self.rank)
    }
    /// Sort value, largest first (card.lua:950). The player can sort by rank or by suit
    fn sort_value(&self, suits_first: bool) -> f64 {
        let m = if self.is_stone() { -1000.0 } else if suits_first { 1000.0 } else { 1.0 };
        let (r, s, o) = (self.rank as usize, self.suit as usize, self.origin as usize);
        RANK_CHIPS[r] + SORT_SUIT[s] * m + SORT_ORIGIN[o] * 0.0001 * m + SORT_FACE[r]
    }
    /// Whether it is sorted in front of another card. With equal values the older card comes first
    pub fn sorts_before(&self, other: &Card, suits_first: bool) -> bool {
        let at = |c: &Card| c.sort_value(suits_first);
        at(other).total_cmp(&at(self)).then(self.id.cmp(&other.id)).is_lt()
    }
    /// The player has now seen this card
    pub fn reveal(&mut self) {
        self.hidden = false;
        self.could = 0;
    }
    /// Whether it counts as this suit for a flush. A debuffed Wild Card only counts as its own suit
    pub fn flushes_as(&self, suit: Suit) -> bool {
        !self.is_stone() && (self.suit == suit || (self.is(Enhancement::Wild) && !self.debuffed))
    }
    /// Decides again whether the card is debuffed: when a blind starts and when a card changes (blind.lua:624)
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

/// The order of the hand after drawing
pub fn sort_hand(cards: &mut [Card]) {
    cards.sort_by(|a, b| b.sort_value(false).total_cmp(&a.sort_value(false)).then(a.id.cmp(&b.id)));
}
