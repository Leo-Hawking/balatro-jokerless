//! Coverage table (PLAN section 8.1): every step is counted by the state before and after it.

use balatro_engine::action::Action;
use balatro_engine::card::Card;
use balatro_engine::game::{Phase, Slot, State, positions};
use balatro_engine::item::{Consumable, Item};
use balatro_engine::rules::*;
use balatro_engine::score::poker_hand;
use std::collections::{BTreeMap, BTreeSet};

pub type Counts = BTreeMap<String, u64>;

pub const SCENES: [&str; 17] = [
    "blind started with an empty deck",
    "deck smaller than the hand limit",
    "Arcana Pack opened with an empty deck",
    "all cards drawn in one round, score reached",
    "all cards drawn in one round, score not reached",
    "The Needle with Hieroglyph, 1 hand",
    "The Water with Petroglyph, 0 discards",
    "The Manacle with Paint Brush",
    "hand limit of 2 or less",
    "voucher bought before opening a pack",
    "voucher bought before a reroll",
    "voucher bought before a single card",
    "Blue Seal with full slots",
    "Purple Seal with full slots",
    "shop entered in debt after The Tooth",
    "The Serpent empties the deck",
    "all eight Antes completed",
];
/// Vouchers that matter during a round
const ROUND_VOUCHERS: [Voucher; 9] = [
    Voucher::Grabber,
    Voucher::NachoTong,
    Voucher::Wasteful,
    Voucher::Recyclomancy,
    Voucher::PaintBrush,
    Voucher::Palette,
    Voucher::Hieroglyph,
    Voucher::Petroglyph,
    Voucher::Observatory,
];
const ROUND_BOSSES: [Blind; 3] = [Blind::TheNeedle, Blind::TheWater, Blind::TheManacle];

pub fn combination(c: &Card) -> String {
    format!("combination {:?} {:?} {:?}", c.enhancement, c.edition, c.seal)
}

/// Record of one run. Each edge case counts at most once per run
#[derive(Default)]
pub struct Tracker {
    pub counts: Counts,
    scenes: BTreeSet<&'static str>,
    /// Vouchers bought, but not yet used through a whole Ante
    pending: Vec<Voucher>,
    /// A voucher was bought in this shop
    bought: bool,
}
impl Tracker {
    fn add(&mut self, key: String) {
        *self.counts.entry(key).or_default() += 1;
    }
    fn scene(&mut self, i: usize) {
        if self.scenes.insert(SCENES[i]) {
            self.add(format!("scene {}", SCENES[i]));
        }
    }
    fn used(&mut self, c: Consumable, phase: Phase, how: &str) {
        self.add(format!("consumable {} {how} {phase:?}", c.key()));
        self.add("total consumables used".into());
    }

    pub fn record(&mut self, before: &State, action: Action, after: &State) {
        self.add("total steps".into());
        self.add(format!("action {}", format!("{action:?}").split(['(', ' ']).next().unwrap()));
        let slots_full = before.consumables.len() >= before.consumable_slots;
        let blind = before.blind.map(|b| b.blind);
        match action {
            Action::UseConsumable { slot, .. } => self.used(before.consumables[slot as usize], before.phase, "slot"),
            Action::BuyAndUse(i) => {
                if let Item::Consumable(c) = before.shop[i as usize].item {
                    self.used(c, before.phase, "bought and used");
                }
            }
            Action::PickFromPack { index, .. } => match before.pack[index as usize] {
                Item::Consumable(c) => self.used(c, before.phase, "in pack"),
                Item::Card(_) => self.add("total playing cards taken from packs".into()),
            },
            Action::PlayBlind => self.start_round(before, after),
            Action::Play(set) => {
                self.add(format!("hands against {}", blind.unwrap().key()));
                let cards: Vec<Card> = before.play_positions(set).into_iter().map(|i| before.hand[i]).collect();
                let scoring = poker_hand(&cards).1;
                for (i, c) in cards.iter().enumerate() {
                    if scoring >> i & 1 == 1 && !c.debuffed {
                        self.add(combination(c));
                    }
                }
                if let Some(hand) = after.last_hand {
                    self.add(format!("hand type {}", hand.key()));
                }
            }
            Action::Discard(set) => {
                let purple = |i: usize| before.hand[i].seal == Some(Seal::Purple) && !before.hand[i].debuffed;
                if slots_full && positions(set).any(purple) {
                    self.scene(13);
                }
            }
            Action::BuyVoucher(i) => {
                self.pending.push(before.shop_vouchers[i as usize]);
                self.bought = true;
            }
            Action::OpenPack(_) if self.bought => self.scene(9),
            Action::Reroll if self.bought => self.scene(10),
            Action::BuyCard(_) if self.bought => self.scene(11),
            _ => {}
        }
        if let Phase::Pack(kind) = after.phase
            && !matches!(before.phase, Phase::Pack(_))
        {
            self.add(format!("pack {kind:?}"));
            self.add("total packs opened".into());
            if after.all_cards().next().is_none() && matches!(kind, BoosterKind::Arcana | BoosterKind::Spectral) {
                self.scene(2);
            }
        }
        if matches!(action, Action::Play(_) | Action::Discard(_)) {
            if blind == Some(Blind::TheSerpent) && after.phase == Phase::Hand && after.deck.is_empty() {
                self.scene(15);
            }
            if after.phase != Phase::Hand {
                self.end_round(before, action, after, slots_full);
            }
        }
        self.tags(before, action, after);
        if action == Action::Reroll {
            self.add("total shops generated".into());
        }
    }

    fn start_round(&mut self, before: &State, after: &State) {
        let n = before.all_cards().count();
        self.add(format!("deck size {n:02}"));
        let boss = before.upcoming(before.next_blind);
        if n == 0 {
            self.scene(0);
        } else if n < before.hand_limit() {
            self.scene(1);
        }
        for v in ROUND_VOUCHERS {
            if before.has(v) && ROUND_BOSSES.contains(&boss) {
                self.add(format!("voucher with Boss {} {}", v.key(), boss.key()));
            }
        }
        if after.phase != Phase::Hand {
            return;
        }
        if boss == Blind::TheNeedle && before.has(Voucher::Hieroglyph) && after.hands_left == 1 {
            self.scene(5);
        }
        if boss == Blind::TheWater && before.has(Voucher::Petroglyph) && after.discards_left == 0 {
            self.scene(6);
        }
        if boss == Blind::TheManacle && before.has(Voucher::PaintBrush) {
            self.scene(7);
        }
        if after.hand_limit() <= 2 {
            self.scene(8);
        }
    }

    fn end_round(&mut self, before: &State, action: Action, after: &State, slots_full: bool) {
        self.bought = false;
        let won = matches!(after.phase, Phase::Shop | Phase::Won);
        self.add(format!("total {}", if won { "rounds won" } else { "rounds lost" }));
        if won && before.deck.is_empty() {
            self.scene(3);
        }
        if !won && before.deck.is_empty() && before.hands_left > 1 {
            self.scene(4);
        }
        if after.phase == Phase::Won {
            self.scene(16);
        }
        if after.phase != Phase::Shop {
            return;
        }
        self.add("total shops generated".into());
        let Action::Play(set) = action else { return };
        let held = before.hand.iter().enumerate().filter(|(i, _)| set >> i & 1 == 0).map(|(_, c)| c);
        let blue = held.into_iter().any(|c| c.seal == Some(Seal::Blue) && !c.debuffed);
        let blind = before.blind.unwrap().blind;
        if slots_full && blue && blind != Blind::TheHook {
            self.scene(12);
        }
        if blind == Blind::TheTooth && before.dollars < set.count_ones() as i64 && after.dollars < 0 {
            self.scene(14);
        }
        if before.next_blind == Slot::Boss {
            for v in std::mem::take(&mut self.pending) {
                self.add(format!("voucher {}", v.key()));
            }
        }
    }

    /// A tag that is gone has taken effect
    fn tags(&mut self, before: &State, action: Action, after: &State) {
        let mut had: Vec<TagKind> = before.tags.iter().map(|t| t.kind).collect();
        if action == Action::SkipBlind {
            had.push(before.skip_tags[before.next_blind as usize]);
        }
        for t in &after.tags {
            if let Some(i) = had.iter().position(|k| *k == t.kind) {
                had.remove(i);
            }
        }
        for t in had {
            self.add(format!("tag {}", t.key()));
            self.add("total tags used".into());
        }
    }
}

/// One requirement of the coverage table: how often each item must appear at least
fn requirements() -> Vec<(&'static str, u64, Vec<String>)> {
    let mut consumables = vec![];
    let everywhere = [Phase::BlindSelect, Phase::Hand, Phase::Shop]
        .into_iter()
        .chain([BoosterKind::Arcana, BoosterKind::Spectral, BoosterKind::Celestial, BoosterKind::Standard].map(Phase::Pack));
    for c in Consumable::all().filter(|&c| usable(c)) {
        let needs_hand = c.targets().1 > 0 || (matches!(c, Consumable::Spectral(_)));
        for phase in everywhere.clone() {
            if !needs_hand || matches!(phase, Phase::Hand | Phase::Pack(BoosterKind::Arcana | BoosterKind::Spectral)) {
                consumables.push(format!("consumable {} slot {phase:?}", c.key()));
            }
        }
        let pack = match c {
            Consumable::Tarot(_) => BoosterKind::Arcana,
            Consumable::Planet(_) => BoosterKind::Celestial,
            Consumable::Spectral(_) => BoosterKind::Spectral,
        };
        consumables.push(format!("consumable {} in pack {:?}", c.key(), Phase::Pack(pack)));
        if c.targets().1 == 0 && !matches!(c, Consumable::Spectral(_)) {
            consumables.push(format!("consumable {} bought and used Shop", c.key()));
        }
    }
    let blinds = Blind::ALL.into_iter().filter(|&b| !BLIND_BANNED[b as usize]);
    let mut combos = vec![];
    for enhancement in std::iter::once(None).chain(Enhancement::ALL.map(Some)) {
        for edition in std::iter::once(None).chain(balatro_engine::card::Edition::ALL.map(Some)) {
            for seal in std::iter::once(None).chain(Seal::ALL.map(Some)) {
                let card = Card::new(0, balatro_engine::card::Suit::Spades, 2);
                combos.push(combination(&Card { enhancement, edition, seal, ..card }));
            }
        }
    }
    vec![
        ("consumable", 100, consumables),
        ("hands against", 1000, blinds.map(|b| format!("hands against {}", b.key())).collect()),
        (
            "voucher",
            100,
            Voucher::ALL
                .into_iter()
                .filter(|&v| !VOUCHER_BANNED[v as usize])
                .map(|v| format!("voucher {}", v.key()))
                .collect(),
        ),
        (
            "voucher with Boss",
            100,
            ROUND_VOUCHERS
                .iter()
                .flat_map(|v| ROUND_BOSSES.map(|b| format!("voucher with Boss {} {}", v.key(), b.key())))
                .collect(),
        ),
        ("deck size", 100, (0..=50).map(|n| format!("deck size {n:02}")).collect()),
        (
            "tag",
            100,
            TagKind::ALL
                .into_iter()
                .filter(|&t| !TAG_BANNED[t as usize])
                .map(|t| format!("tag {}", t.key()))
                .collect(),
        ),
        ("combination", 100, combos),
        ("hand type", 100, HandKind::ALL.iter().map(|h| format!("hand type {}", h.key())).collect()),
        ("scene", 100, SCENES.iter().map(|s| format!("scene {s}")).collect()),
        (
            "total",
            10_000,
            ["shops generated", "packs opened", "consumables used", "tags used"].map(|k| format!("total {k}")).to_vec(),
        ),
    ]
}
/// Consumables that can be used in this challenge
fn usable(c: Consumable) -> bool {
    use Spectral::*;
    match c {
        Consumable::Tarot(t) => !TAROT_BANNED[t as usize] && t != Tarot::TheWheelOfFortune,
        Consumable::Planet(_) => true,
        Consumable::Spectral(s) => {
            !SPECTRAL_BANNED[s as usize] && !matches!(s, TheSoul | BlackHole | Ankh | Hex | Ectoplasm)
        }
    }
}

/// Prints the coverage table and returns whether every requirement is met
pub fn report(counts: &Counts, short: bool) -> bool {
    let mut all_met = true;
    for (name, minimum, keys) in requirements() {
        let get = |k: &String| counts.get(k).copied().unwrap_or(0);
        let least = keys.iter().min_by_key(|k| get(k)).unwrap();
        let missing: Vec<_> = keys.iter().filter(|k| get(k) < minimum).collect();
        println!("{name}: {} items, at least {minimum} times each; the rarest is {least}, {} times", keys.len(), get(least));
        if !missing.is_empty() {
            all_met = false;
            println!("  {} not met:", missing.len());
            missing.iter().take(if short { 12 } else { usize::MAX }).for_each(|k| println!("    {k}: {}", get(k)));
        }
    }
    all_met
}
