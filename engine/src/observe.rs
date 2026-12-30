//! What the player can see (PLAN section 6.7). Training and search may only take information from here.
//!
//! Not visible: the order of the deck, which card a hidden card is, vouchers and Orbital hand types not yet shown, and the state of the random numbers.
//! The place of a hidden card in both sort orders is visible; everything that follows from it is in `maybe`.
//! Anything not listed in `Observation` is not public.

use crate::card::{Card, Edition, Suit};
use crate::game::{Phase, Slot, State};
use crate::guess::{Guess, hidden};
use crate::item::{Consumable, Item, Tag, sell_price};
use crate::rules::*;
use crate::score::Levels;

/// A visible card. It has no creation number: that would tell where the card came from
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Face {
    pub suit: Suit,
    pub rank: u8,
    pub enhancement: Option<Enhancement>,
    pub edition: Option<Edition>,
    pub seal: Option<Seal>,
    pub played_this_ante: bool,
    pub debuffed: bool,
}
impl From<&Card> for Face {
    fn from(c: &Card) -> Self {
        let Card { suit, rank, enhancement, edition, seal, played_this_ante, debuffed, .. } = *c;
        Self { suit, rank, enhancement, edition, seal, played_this_ante, debuffed }
    }
}

impl Face {
    /// For sorting. Covers every field, so cards with the same value are exactly alike
    fn key(&self) -> u32 {
        let Face { suit, rank, enhancement, edition, seal, played_this_ante, debuffed } = *self;
        let some = |x: Option<u8>| x.map_or(0, |x| x as u32 + 1);
        [
            rank as u32,
            some(enhancement.map(|e| e as u8)),
            some(edition.map(|e| e as u8)),
            some(seal.map(|s| s as u8)),
            played_this_ante as u32,
            debuffed as u32,
        ]
        .into_iter()
        .fold(suit as u32, |key, x| key << 4 | x)
    }
}

/// How many guesses are given for hidden cards
pub const VERSIONS: usize = 12;

/// A card in hand; `face` is None for a hidden card
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandCard {
    pub face: Option<Face>,
    /// Must be selected because of Cerulean Bell
    pub forced: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Goods {
    Card(Face),
    Consumable(Consumable),
}
impl From<&Item> for Goods {
    fn from(item: &Item) -> Self {
        match item {
            Item::Card(c) => Self::Card(c.into()),
            Item::Consumable(c) => Self::Consumable(*c),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub phase: Phase,
    pub ante: i32,
    pub round: u32,
    pub dollars: i64,
    pub chips: f64,
    pub score_scale: f64,

    pub next_blind: Slot,
    /// The three blinds of this Ante and their targets
    pub blinds: [Blind; 3],
    pub targets: [f64; 3],
    /// Target of the blind being played, 0 outside a round
    pub target: f64,
    pub skip_tags: [TagKind; 2],
    /// The hand type an Orbital Tag would upgrade
    pub orbital: [Option<HandKind>; 2],
    pub boss_rerolled: bool,
    pub bosses_used: [u8; Blind::ALL.len()],
    /// The Eye: hand types already played this round
    pub eye_used: u16,
    /// The Mouth: the hand type locked in this round
    pub mouth_hand: Option<HandKind>,

    pub hands_left: i32,
    pub discards_left: i32,
    pub hands_played: u32,
    pub discards_used: u32,
    pub round_hands: i32,
    pub round_discards: i32,
    pub hand_size: i32,
    /// How much of the number above is temporary, from a Juggle Tag
    pub extra_hand_size: i32,

    /// Visible cards first, hidden cards last. Hand positions in actions follow this order
    pub hand: Vec<HandCard>,
    /// What the hidden cards in hand can be: [`VERSIONS`] equally likely guesses, each naming every hidden card in turn. Empty without hidden cards
    pub maybe: Vec<Vec<Face>>,
    pub deck_count: usize,
    /// Cards not seen yet: the deck plus the hidden cards in hand and in the discard pile. Sorted, so the order gives nothing away
    pub unseen: Vec<Face>,
    /// The visible cards of the discard pile, sorted
    pub discard: Vec<Face>,
    pub discard_hidden: usize,

    pub levels: Levels,
    pub times_played: [u32; HandKind::ALL.len()],
    pub visible: [bool; HandKind::ALL.len()],
    pub most_played: HandKind,
    pub last_hand: Option<HandKind>,
    pub total_hands_played: u32,
    pub unused_discards: u32,
    pub skips: u32,

    /// Consumables and what they sell for
    pub consumables: Vec<(Consumable, i64)>,
    pub consumable_slots: usize,
    pub last_used: Option<Consumable>,
    pub vouchers: u32,
    /// This Ante's voucher; not shown before the first shop
    pub voucher: Option<Voucher>,
    pub tags: Vec<Tag>,

    /// What is in the shop and what it costs
    pub shop: Vec<(Goods, i64)>,
    pub shop_vouchers: Vec<(Voucher, i64)>,
    pub shop_packs: Vec<(Booster, i64)>,
    pub reroll_cost: i64,

    pub pack: Vec<Goods>,
    pub pack_choices: usize,
}

impl State {
    /// Whether this Ante's voucher has been shown. Every later change is followed by a shop at once, so it is unknown only before the first shop
    pub fn voucher_known(&self) -> bool {
        self.round >= 2 || (self.round == 1 && self.blind.is_none())
    }
    /// The Orbital hand type written on the blind-select screen
    pub fn orbital_shown(&self, slot: Slot) -> Option<HandKind> {
        let i = slot as usize;
        let offered = self.skip_tags.get(i) == Some(&TagKind::Orbital);
        self.orbital.iter().find(|(ante, _)| offered && *ante == self.ante).map(|(_, hands)| hands[i])
    }
    /// Cards not seen yet, without the bottom of the deck whose place is already public. Sorted by creation number, so their place stays secret
    pub fn unseen(&self) -> Vec<Card> {
        let hidden = self.hand.iter().chain(&self.discard).filter(|c| c.hidden);
        let all = self.deck[self.known_bottom..].iter().chain(hidden);
        let mut all: Vec<Card> = all.map(|&c| Card { hidden: false, face_down: false, forced: false, could: 0, ..c }).collect();
        all.sort_unstable_by_key(|c| c.id);
        all
    }
    /// See `Observation::maybe`. Lines up all possibilities and takes them at even steps, so the same position always gives the same guesses
    fn maybe(&self) -> Vec<Vec<Face>> {
        let at = hidden(&self.hand);
        if at.is_empty() {
            return vec![];
        }
        let pool = self.unseen();
        let guess = Guess::new(&self.hand, &at, &pool);
        let one = |v: usize| guess.pick((v as f64 + 0.5) / VERSIONS as f64, |n| v % n);
        (0..VERSIONS).map(|v| one(v).into_iter().map(|j| (&pool[j]).into()).collect()).collect()
    }

    /// `order`: the real position of every card in hand, hidden cards last, see `Env`
    pub fn observe(&self, order: &[u8]) -> Observation {
        debug_assert!(order.is_sorted_by_key(|&i| self.hand[i as usize].hidden));
        let hidden = self.hand.iter().chain(&self.discard).filter(|c| c.hidden);
        let mut unseen: Vec<Face> = self.deck.iter().chain(hidden).map(Face::from).collect();
        let mut discard: Vec<Face> = self.discard.iter().filter(|c| !c.hidden).map(Face::from).collect();
        unseen.sort_unstable_by_key(Face::key);
        discard.sort_unstable_by_key(Face::key);
        let blinds = [Slot::Small, Slot::Big, Slot::Boss].map(|slot| self.upcoming(slot));
        Observation {
            phase: self.phase,
            ante: self.ante,
            round: self.round,
            dollars: self.dollars,
            chips: self.chips,
            score_scale: self.score_scale,
            next_blind: self.next_blind,
            blinds,
            targets: blinds.map(|b| self.target_for(b)),
            target: if self.blind.is_some() { self.target } else { 0.0 },
            skip_tags: self.skip_tags,
            orbital: [self.orbital_shown(Slot::Small), self.orbital_shown(Slot::Big)],
            boss_rerolled: self.boss_rerolled,
            bosses_used: self.bosses_used,
            eye_used: self.blind.map_or(0, |b| b.eye_used),
            mouth_hand: self.blind.and_then(|b| b.mouth_hand),
            hands_left: self.hands_left,
            discards_left: self.discards_left,
            hands_played: self.hands_played,
            discards_used: self.discards_used,
            round_hands: self.round_hands,
            round_discards: self.round_discards,
            hand_size: self.hand_size,
            extra_hand_size: self.extra_hand_size,
            hand: order
                .iter()
                .map(|&i| &self.hand[i as usize])
                .map(|c| HandCard { face: (!c.hidden).then(|| c.into()), forced: c.forced })
                .collect(),
            maybe: self.maybe(),
            deck_count: self.deck.len(),
            unseen,
            discard_hidden: self.discard.len() - discard.len(),
            discard,
            levels: self.levels,
            times_played: self.times_played,
            visible: self.visible,
            most_played: self.most_played,
            last_hand: self.last_hand,
            total_hands_played: self.total_hands_played,
            unused_discards: self.unused_discards,
            skips: self.skips,
            consumables: self.consumables.iter().map(|&c| (c, sell_price(c, self.discount))).collect(),
            consumable_slots: self.consumable_slots,
            last_used: self.last_used,
            vouchers: self.vouchers,
            voucher: self.voucher.filter(|_| self.voucher_known()),
            tags: self.tags.clone(),
            shop: self.shop.iter().map(|o| ((&o.item).into(), self.item_cost(o))).collect(),
            shop_vouchers: self.shop_vouchers.iter().map(|&v| (v, self.voucher_cost(v))).collect(),
            shop_packs: self.shop_packs.iter().map(|o| (o.item, self.pack_cost(o))).collect(),
            reroll_cost: self.reroll_cost,
            pack: self.pack.iter().map(Goods::from).collect(),
            pack_choices: self.pack_choices,
        }
    }
}
