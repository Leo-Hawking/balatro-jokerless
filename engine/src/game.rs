//! State and flow of one Jokerless run. For the rules and where they come from see docs/MECHANICS.md.

use crate::action::{Action, CardSet, Targets};
use crate::card::{Card, Edition, sort_hand};
use crate::guess;
use crate::item::{Consumable, Item, Offer, Tag, price, sell_price};
use crate::rng::{Key, Rng};
use crate::rules::*;
use crate::score::{BlindState, Levels, Score, Table, hook_discards, play_order, score};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    BlindSelect,
    Hand,
    Shop,
    Pack(BoosterKind),
    Won,
    Lost,
}
impl Phase {
    pub fn is_over(self) -> bool {
        matches!(self, Phase::Won | Phase::Lost)
    }
    /// There is a hand to choose targets from
    fn has_hand(self) -> bool {
        matches!(self, Phase::Hand | Phase::Pack(BoosterKind::Arcana | BoosterKind::Spectral))
    }
}

/// The three blinds of an Ante
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Slot {
    Small,
    Big,
    Boss,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Illegal(pub &'static str);
type Check<T = ()> = Result<T, Illegal>;
fn require(ok: bool, why: &'static str) -> Check {
    if ok { Ok(()) } else { Err(Illegal(why)) }
}

/// What happened during a step. Only things the player can see
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    BlindStarted { blind: Blind, target: f64 },
    HandScored { hand: HandKind, chips: f64, mult: f64, score: f64 },
    /// How many cards The Hook discarded
    HookDiscarded(usize),
    /// Income of the round, without Gold Cards
    BlindDefeated { blind: Blind, income: i64 },
    /// The deck gained or lost a card
    CardAdded(Card),
    CardDestroyed(Card),
    /// A consumable created by an effect, not bought
    ConsumableCreated(Consumable),
    TagGained(TagKind),
    TagUsed(TagKind),
    LevelChanged { hand: HandKind, level: u32 },
    /// Net change of money in this step
    DollarsChanged(i64),
    Won,
    Lost,
}

/// Hands and discards are signed: Hieroglyph can make the number shown in the shop too small for a while
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub phase: Phase,
    pub ante: i32,
    pub round: u32,
    pub dollars: i64,
    pub chips: f64,
    /// Target score; only meaningful during a round
    pub target: f64,
    /// Factor on the target score: 1 in real games, lower in tests
    pub score_scale: f64,

    pub next_blind: Slot,
    pub boss: Blind,
    pub boss_rerolled: bool,
    /// Tags for skipping the Small and the Big Blind
    pub skip_tags: [TagKind; 2],
    /// The blind being played
    pub blind: Option<BlindState>,
    pub bosses_used: [u8; Blind::ALL.len()],
    /// Orbital hand types for the three blind positions of each Ante
    pub orbital: Vec<(i32, [HandKind; 3])>,
    /// The Fish: the next cards drawn are face down
    pub fish_ready: bool,

    pub hands_left: i32,
    pub discards_left: i32,
    pub hands_played: u32,
    pub discards_used: u32,
    /// Hands and discards per round
    pub round_hands: i32,
    pub round_discards: i32,
    /// Can be negative; the limit then counts as 0
    pub hand_size: i32,
    /// Temporary hand size from Juggle Tags
    pub extra_hand_size: i32,

    /// The last card is the top of the deck
    pub deck: Vec<Card>,
    pub hand: Vec<Card>,
    pub discard: Vec<Card>,
    pub next_id: u32,
    /// How many cards at the bottom of the deck have a public place (hand cards returned after a pack, newly bought cards); 0 again after a shuffle
    pub known_bottom: usize,

    pub levels: Levels,
    pub times_played: [u32; HandKind::ALL.len()],
    pub visible: [bool; HandKind::ALL.len()],
    pub most_played: HandKind,
    pub last_hand: Option<HandKind>,
    pub total_hands_played: u32,
    pub unused_discards: u32,
    pub skips: u32,

    pub consumables: Vec<Consumable>,
    pub consumable_slots: usize,
    /// Consumables "in play", one bit per Consumable::index
    pub in_play: u64,
    pub last_used: Option<Consumable>,

    /// One bit per Voucher index
    pub vouchers: u32,
    /// The fixed voucher of this Ante
    pub voucher: Option<Voucher>,
    pub tags: Vec<Tag>,

    pub shop: Vec<Offer<Item>>,
    pub shop_vouchers: Vec<Voucher>,
    pub shop_packs: Vec<Offer<Booster>>,
    pub shop_slots: usize,
    pub reroll_cost: i64,
    pub reroll_base: i64,
    pub reroll_increase: i64,
    /// D6 Tag
    pub reroll_override: Option<i64>,

    pub pack: Vec<Item>,
    pub pack_choices: usize,
    /// Whether closing the pack leads back to blind select (a pack from a tag) or to the shop
    pub pack_from_tag: bool,

    pub tarot_rate: f64,
    pub planet_rate: f64,
    pub card_rate: f64,
    pub edition_rate: f64,
    pub discount: f64,
    pub interest_cap: i64,

    /// Events of the latest step
    pub events: Vec<Event>,
}

/// Positions in a bit mask, from left to right
pub fn positions(set: CardSet) -> impl Iterator<Item = usize> {
    (0..64).filter(move |i| set >> i & 1 == 1)
}

impl State {
    pub fn new(rng: &mut impl Rng) -> Self {
        let deck: Vec<Card> =
            CARDS_BY_KEY.iter().enumerate().map(|(i, &(suit, rank))| Card::new(i as u32 + 1, suit, rank)).collect();
        let mut s = State {
            phase: Phase::BlindSelect,
            ante: 1,
            round: 0,
            dollars: START_DOLLARS,
            chips: 0.0,
            target: 0.0,
            score_scale: 1.0,
            next_blind: Slot::Small,
            boss: Blind::TheHook,
            boss_rerolled: false,
            skip_tags: [TagKind::Handy; 2],
            blind: None,
            bosses_used: [0; Blind::ALL.len()],
            orbital: vec![],
            fish_ready: false,
            hands_left: START_HANDS as i32,
            discards_left: START_DISCARDS as i32,
            hands_played: 0,
            discards_used: 0,
            round_hands: START_HANDS as i32,
            round_discards: START_DISCARDS as i32,
            hand_size: START_HAND_SIZE as i32,
            extra_hand_size: 0,
            next_id: deck.len() as u32 + 1,
            deck,
            hand: vec![],
            discard: vec![],
            known_bottom: 0,
            levels: Levels::default(),
            times_played: [0; HandKind::ALL.len()],
            visible: HAND_VISIBLE,
            most_played: HandKind::HighCard,
            last_hand: None,
            total_hands_played: 0,
            unused_discards: 0,
            skips: 0,
            consumables: vec![],
            consumable_slots: START_CONSUMABLE_SLOTS as usize,
            in_play: 0,
            last_used: None,
            vouchers: 0,
            voucher: None,
            tags: vec![],
            shop: vec![],
            shop_vouchers: vec![],
            shop_packs: vec![],
            shop_slots: SHOP_SLOTS as usize,
            reroll_cost: START_REROLL_COST,
            reroll_base: START_REROLL_COST,
            reroll_increase: 0,
            reroll_override: None,
            pack: vec![],
            pack_choices: 0,
            pack_from_tag: false,
            tarot_rate: TAROT_RATE,
            planet_rate: PLANET_RATE,
            card_rate: CARD_RATE,
            edition_rate: EDITION_RATE,
            discount: 0.0,
            interest_cap: INTEREST_CAP,
            events: vec![],
        };
        s.boss = s.draw_boss(rng);
        s.voucher = Some(s.draw_voucher(false, rng));
        s.skip_tags = [s.draw_tag(rng), s.draw_tag(rng)];
        s.shuffle_deck("shuffle", rng);
        s.enter_blind_select(rng);
        s
    }

    /// For custom starts: go straight to the Small Blind of a later Ante
    pub(crate) fn skip_to(&mut self, ante: i32, rng: &mut impl Rng) {
        for a in self.ante + 1..=ante {
            self.ante = a;
            self.boss = self.draw_boss(rng);
            self.round += 3;
        }
        self.voucher = Some(self.draw_voucher(false, rng));
        self.skip_tags = [self.draw_tag(rng), self.draw_tag(rng)];
        self.enter_blind_select(rng);
    }

    pub fn has(&self, v: Voucher) -> bool {
        self.vouchers >> v as u32 & 1 == 1
    }
    pub fn hand_limit(&self) -> usize {
        self.hand_size.max(0) as usize
    }
    /// All playing cards
    pub fn all_cards(&self) -> impl Iterator<Item = &Card> {
        self.deck.iter().chain(&self.hand).chain(&self.discard)
    }
    fn each_card(&mut self, f: impl FnMut(&mut Card)) {
        self.deck.iter_mut().chain(&mut self.hand).chain(&mut self.discard).for_each(f);
    }
    fn blind_is(&self, b: Blind) -> bool {
        self.blind.is_some_and(|s| s.blind == b)
    }
    pub fn upcoming(&self, slot: Slot) -> Blind {
        match slot {
            Slot::Small => Blind::SmallBlind,
            Slot::Big => Blind::BigBlind,
            Slot::Boss => self.boss,
        }
    }
    pub fn item_cost(&self, o: &Offer<Item>) -> i64 {
        if o.free { 0 } else { o.item.cost(self.discount) }
    }
    pub fn pack_cost(&self, o: &Offer<Booster>) -> i64 {
        if o.free { 0 } else { price(BOOSTER_COST[o.item as usize], self.discount) }
    }
    pub fn voucher_cost(&self, v: Voucher) -> i64 {
        price(VOUCHER_COST[v as usize], self.discount)
    }
    /// Free items can be taken even while in debt
    fn affordable(&self, cost: i64) -> Check {
        require(cost <= self.dollars || cost == 0, "not enough money")
    }

    // ------------------------------------------------------------ Legality

    /// Returns the reason if the action is illegal; the state does not change
    pub fn check(&self, action: Action) -> Check {
        use Phase::*;
        let phase = |ok: bool| require(ok, "this action is not possible in the current phase");
        match action {
            Action::PlayBlind => phase(self.phase == BlindSelect),
            Action::SkipBlind => {
                phase(self.phase == BlindSelect)?;
                require(self.next_blind != Slot::Boss, "the Boss cannot be skipped")
            }
            Action::RerollBoss => {
                phase(self.phase == BlindSelect)?;
                require(
                    self.has(Voucher::Retcon) || (self.has(Voucher::DirectorsCut) && !self.boss_rerolled),
                    "the Boss cannot be rerolled",
                )?;
                require(self.dollars >= BOSS_REROLL_COST, "not enough money")
            }
            Action::Play(set) | Action::Discard(set) => {
                phase(self.phase == Hand)?;
                self.check_selection(set, 1, 5)?;
                require(matches!(action, Action::Play(_)) || self.discards_left > 0, "no discards left")
            }
            Action::BuyCard(i) => {
                phase(self.phase == Shop)?;
                let offer = self.shop.get(i as usize).ok_or(Illegal("no such card"))?;
                self.affordable(self.item_cost(offer))?;
                let room = self.consumables.len() < self.consumable_slots;
                require(room || matches!(offer.item, Item::Card(_)), "no free slot")
            }
            Action::BuyAndUse(i) => {
                phase(self.phase == Shop)?;
                let offer = self.shop.get(i as usize).ok_or(Illegal("no such card"))?;
                self.affordable(self.item_cost(offer))?;
                match offer.item {
                    Item::Consumable(c) => self.check_use(c, false, Targets::None),
                    Item::Card(_) => Err(Illegal("not a consumable")),
                }
            }
            Action::BuyVoucher(i) => {
                phase(self.phase == Shop)?;
                let v = self.shop_vouchers.get(i as usize).ok_or(Illegal("no such voucher"))?;
                require(self.voucher_cost(*v) <= self.dollars, "not enough money")
            }
            Action::OpenPack(i) => {
                phase(self.phase == Shop)?;
                let pack = self.shop_packs.get(i as usize).ok_or(Illegal("no such pack"))?;
                self.affordable(self.pack_cost(pack))
            }
            Action::Reroll => {
                phase(self.phase == Shop)?;
                self.affordable(self.reroll_cost)
            }
            Action::LeaveShop => phase(self.phase == Shop),
            Action::PickFromPack { index, targets } => {
                phase(matches!(self.phase, Pack(_)))?;
                match self.pack.get(index as usize).ok_or(Illegal("no such card"))? {
                    Item::Card(_) => require(targets == Targets::None, "playing cards take no targets"),
                    Item::Consumable(c) => self.check_use(*c, false, targets),
                }
            }
            Action::SkipPack => phase(matches!(self.phase, Pack(_))),
            Action::UseConsumable { slot, targets } => {
                phase(!self.phase.is_over())?;
                let c = self.consumables.get(slot as usize).ok_or(Illegal("no such consumable"))?;
                self.check_use(*c, true, targets)
            }
            Action::SellConsumable(slot) => {
                phase(!self.phase.is_over())?;
                require((slot as usize) < self.consumables.len(), "no such consumable")
            }
        }
    }

    /// The number of selected cards is in range, all are in hand, and every forced card is included
    fn check_selection(&self, set: CardSet, min: usize, max: usize) -> Check {
        let n = set.count_ones() as usize;
        require((min..=max).contains(&n), "wrong number of cards selected")?;
        require(64 - set.leading_zeros() as usize <= self.hand.len(), "no such card in hand")?;
        let ok = self.hand.iter().enumerate().all(|(i, c)| !c.forced || set >> i & 1 == 1);
        require(ok, "the forced card must be selected")
    }

    /// `from_slot`: a consumable used from a slot frees that slot first
    fn check_use(&self, c: Consumable, from_slot: bool, targets: Targets) -> Check {
        let (min, max) = c.targets();
        if max > 0 {
            require(self.phase.has_hand(), "there is no hand to select from now")?;
            let set = match targets {
                Targets::Set(set) if c != Consumable::Tarot(Tarot::Death) => set,
                Targets::Ordered { change, copy_from } if c == Consumable::Tarot(Tarot::Death) => {
                    require(change != copy_from && change < 64 && copy_from < 64, "select two different cards")?;
                    1 << change | 1 << copy_from
                }
                _ => return Err(Illegal("wrong kind of target")),
            };
            self.check_selection(set, min, max)?;
            let plain = positions(set).all(|i| self.hand[i].edition.is_none());
            return require(plain || c != Consumable::Spectral(Spectral::Aura), "this card already has an edition");
        }
        require(targets == Targets::None, "this card takes no targets")?;
        let room = from_slot || self.consumables.len() < self.consumable_slots;
        match c {
            Consumable::Planet(_) => Ok(()),
            Consumable::Tarot(Tarot::TheHermit | Tarot::Temperance) => Ok(()),
            Consumable::Tarot(Tarot::TheEmperor | Tarot::TheHighPriestess) => require(room, "no free slot"),
            Consumable::Tarot(Tarot::TheFool) => {
                require(room, "no free slot")?;
                let copies = self.last_used.is_some_and(|l| l != Consumable::Tarot(Tarot::TheFool));
                require(copies, "nothing to copy")
            }
            Consumable::Spectral(
                Spectral::Familiar
                | Spectral::Grim
                | Spectral::Incantation
                | Spectral::Immolate
                | Spectral::Sigil
                | Spectral::Ouija,
            ) => require(self.phase.has_hand() && self.hand.len() > 1, "fewer than 2 cards in hand"),
            _ => Err(Illegal("this card has no effect in this challenge")),
        }
    }

    /// All legal actions. Never empty unless the run is over
    pub fn legal_actions(&self) -> Vec<Action> {
        let mut all = vec![Action::PlayBlind, Action::SkipBlind, Action::RerollBoss, Action::Reroll];
        all.extend([Action::LeaveShop, Action::SkipPack]);
        if self.phase == Phase::Hand {
            for set in self.selections(1, 5) {
                all.extend([Action::Play(set), Action::Discard(set)]);
            }
        }
        for i in 0..self.shop.len() as u8 {
            all.extend([Action::BuyCard(i), Action::BuyAndUse(i)]);
        }
        all.extend((0..self.shop_vouchers.len() as u8).map(Action::BuyVoucher));
        all.extend((0..self.shop_packs.len() as u8).map(Action::OpenPack));
        for (i, item) in self.pack.iter().enumerate() {
            let index = i as u8;
            let targets = match item {
                Item::Card(_) => vec![Targets::None],
                Item::Consumable(c) => self.target_choices(*c),
            };
            all.extend(targets.into_iter().map(|targets| Action::PickFromPack { index, targets }));
        }
        for (i, c) in self.consumables.iter().enumerate() {
            let slot = i as u8;
            all.push(Action::SellConsumable(slot));
            all.extend(self.target_choices(*c).into_iter().map(|targets| Action::UseConsumable { slot, targets }));
        }
        all.retain(|a| self.check(*a).is_ok());
        all
    }
    fn target_choices(&self, c: Consumable) -> Vec<Targets> {
        let n = self.hand.len() as u8;
        match (c, c.targets()) {
            (_, (_, 0)) => vec![Targets::None],
            (Consumable::Tarot(Tarot::Death), _) => (0..n)
                .flat_map(|change| (0..n).map(move |copy_from| Targets::Ordered { change, copy_from }))
                .collect(),
            (_, (min, max)) => self.selections(min, max).into_iter().map(Targets::Set).collect(),
        }
    }
    /// All ways to select min to max cards from the hand
    fn selections(&self, min: usize, max: usize) -> Vec<CardSet> {
        let (mut out, mut layer) = (vec![], vec![0u64]);
        for size in 1..=max {
            layer = layer
                .iter()
                .flat_map(|&s| (64 - s.leading_zeros() as usize..self.hand.len()).map(move |i| s | 1 << i))
                .collect();
            if size >= min {
                out.extend(&layer);
            }
        }
        out
    }

    // ------------------------------------------------------------ Carrying out actions

    pub fn step(&mut self, action: Action, rng: &mut impl Rng) -> Check {
        self.check(action)?;
        self.events.clear();
        let (dollars, levels) = (self.dollars, self.levels);
        self.apply(action, rng);
        for hand in HandKind::ALL {
            let level = self.levels.0[hand as usize];
            if level != levels.0[hand as usize] {
                self.events.push(Event::LevelChanged { hand, level });
            }
        }
        if self.dollars != dollars {
            self.events.push(Event::DollarsChanged(self.dollars - dollars));
        }
        match self.phase {
            Phase::Won => self.events.push(Event::Won),
            Phase::Lost => self.events.push(Event::Lost),
            _ => {}
        }
        Ok(())
    }

    fn apply(&mut self, action: Action, rng: &mut impl Rng) {
        match action {
            Action::PlayBlind => self.start_round(rng),
            Action::SkipBlind => self.skip_blind(rng),
            Action::RerollBoss => {
                self.dollars -= BOSS_REROLL_COST;
                self.reroll_boss(rng);
                self.run_blind_tags(rng);
            }
            Action::Play(set) => self.play(set, rng),
            Action::Discard(set) => self.discard_cards(set, rng),
            Action::BuyCard(i) => {
                let offer = self.shop.remove(i as usize);
                self.dollars -= self.item_cost(&offer);
                match offer.item {
                    Item::Card(c) => self.add_to_deck(c),
                    Item::Consumable(c) => self.consumables.push(c),
                }
            }
            Action::BuyAndUse(i) => {
                let offer = self.shop.remove(i as usize);
                self.dollars -= self.item_cost(&offer);
                if let Item::Consumable(c) = offer.item {
                    self.use_consumable(c, Targets::None, rng);
                }
            }
            Action::BuyVoucher(i) => {
                let v = self.shop_vouchers.remove(i as usize);
                self.dollars -= self.voucher_cost(v);
                self.voucher = None;
                self.redeem(v, rng);
            }
            Action::OpenPack(i) => {
                let offer = self.shop_packs.remove(i as usize);
                self.dollars -= self.pack_cost(&offer);
                self.open_pack(offer.item, false, rng);
            }
            Action::Reroll => {
                self.dollars -= self.reroll_cost;
                self.reroll_increase += 1;
                self.update_reroll_cost();
                self.clear_shop_cards();
                self.fill_shop(rng);
            }
            Action::LeaveShop => {
                self.clear_shop_cards();
                self.shop_vouchers.clear();
                self.shop_packs.clear();
                self.enter_blind_select(rng);
            }
            Action::PickFromPack { index, targets } => {
                match self.pack.remove(index as usize) {
                    Item::Card(c) => self.add_to_deck(c),
                    Item::Consumable(c) => self.use_consumable(c, targets, rng),
                }
                self.pack_choices -= 1;
                if self.pack_choices == 0 {
                    self.close_pack(rng);
                }
            }
            Action::SkipPack => self.close_pack(rng),
            Action::UseConsumable { slot, targets } => {
                let c = self.consumables.remove(slot as usize);
                self.use_consumable(c, targets, rng);
                if self.phase == Phase::Hand && self.hand.is_empty() {
                    self.refill_empty_hand(rng);
                }
            }
            Action::SellConsumable(slot) => {
                let c = self.consumables.remove(slot as usize);
                self.dollars += sell_price(c, self.discount);
                self.release(c);
            }
        }
    }

    /// A new playing card goes to the bottom of the deck
    fn add_to_deck(&mut self, card: Card) {
        self.deck.insert(0, card);
        self.known_bottom += 1;
        self.events.push(Event::CardAdded(card));
    }

    // ------------------------------------------------------------ Choosing a blind

    fn enter_blind_select(&mut self, rng: &mut impl Rng) {
        self.phase = Phase::BlindSelect;
        if !self.orbital.iter().any(|(a, _)| *a == self.ante) {
            let hands = std::array::from_fn(|_| self.draw_orbital(rng));
            self.orbital.push((self.ante, hands));
        }
        self.run_money_tags();
        self.run_blind_tags(rng);
    }

    pub(crate) fn draw_orbital(&self, rng: &mut impl Rng) -> HandKind {
        let choices: Vec<HandKind> = HAND_PAIRS_ORDER.into_iter().filter(|&h| self.visible[h as usize]).collect();
        choices[rng.pick("orbital", choices.len()) - 1]
    }

    fn skip_blind(&mut self, rng: &mut impl Rng) {
        self.skips += 1;
        let kind = self.skip_tags[self.next_blind as usize];
        let hands = self.orbital.iter().find(|(a, _)| *a == self.ante).map(|(_, h)| h[self.next_blind as usize]);
        self.next_blind = if self.next_blind == Slot::Small { Slot::Big } else { Slot::Boss };
        self.gain_tag(Tag { kind, hand: hands.filter(|_| kind == TagKind::Orbital) });
        self.run_money_tags();
        self.run_blind_tags(rng);
    }

    /// Each Double Tag held gives one more copy; not when the new tag is a Double Tag itself
    pub fn gain_tag(&mut self, tag: Tag) {
        let mut copies = 0;
        if tag.kind != TagKind::Double {
            copies = self.tags.iter().filter(|t| t.kind == TagKind::Double).count();
            self.tags.retain(|t| t.kind != TagKind::Double);
        }
        self.tags.extend(std::iter::repeat_n(tag, copies + 1));
        self.events.push(Event::TagGained(tag.kind));
    }
    fn take_tag(&mut self, kinds: &[TagKind]) -> Option<Tag> {
        let i = self.tags.iter().position(|t| kinds.contains(&t.kind))?;
        let tag = self.tags.remove(i);
        self.events.push(Event::TagUsed(tag.kind));
        Some(tag)
    }

    /// Tags that pay or upgrade at once
    fn run_money_tags(&mut self) {
        use TagKind::*;
        while let Some(tag) = self.take_tag(&[Handy, Garbage, Skip, Economy, Orbital]) {
            self.dollars += match tag.kind {
                Handy => HANDY_DOLLARS * self.total_hands_played as i64,
                Garbage => GARBAGE_DOLLARS * self.unused_discards as i64,
                Skip => SKIP_DOLLARS * self.skips as i64,
                Economy => self.dollars.clamp(0, ECONOMY_MAX),
                _ => 0,
            };
            if let Some(hand) = tag.hand {
                self.levels.0[hand as usize] += ORBITAL_LEVELS as u32;
            }
        }
    }
    /// Tags that reroll the Boss or give a pack. An opened pack comes first; the next tag is handled after it is closed
    fn run_blind_tags(&mut self, rng: &mut impl Rng) {
        use TagKind::*;
        while let Some(tag) = self.take_tag(&[Boss, Standard, Charm, Meteor, Ethereal]) {
            let pack = match tag.kind {
                Standard => Booster::StandardMega1,
                Charm => Booster::ArcanaMega1,
                Meteor => Booster::CelestialMega1,
                Ethereal => Booster::SpectralNormal1,
                _ => {
                    self.reroll_boss(rng);
                    continue;
                }
            };
            return self.open_pack(pack, true, rng);
        }
    }

    fn reroll_boss(&mut self, rng: &mut impl Rng) {
        self.boss_rerolled = true;
        self.boss = self.draw_boss(rng);
    }

    // ------------------------------------------------------------ During a round

    fn reset_counts(&mut self) {
        self.discards_left = self.round_discards.max(0);
        self.hands_left = self.round_hands.max(1);
    }

    fn start_round(&mut self, rng: &mut impl Rng) {
        self.round += 1;
        self.reset_counts();
        self.hands_played = 0;
        self.discards_used = 0;
        self.reroll_increase = 0;
        self.update_reroll_cost();
        let blind = self.upcoming(self.next_blind);
        self.set_blind(blind);
        self.events.push(Event::BlindStarted { blind, target: self.target });
        self.shuffle_deck(Key::at("nr", self.ante), rng);
        self.draw_to_hand(rng);
    }

    /// The target if this blind were played now
    pub fn target_for(&self, blind: Blind) -> f64 {
        let amount = BLIND_AMOUNTS[self.ante.clamp(0, WIN_ANTE as i32) as usize];
        amount * BLIND_MULT[blind as usize] * self.score_scale
    }

    pub fn set_blind(&mut self, blind: Blind) {
        self.blind = Some(BlindState::new(blind));
        self.target = self.target_for(blind);
        self.fish_ready = false;
        match blind {
            Blind::TheWater => self.discards_left = 0,
            Blind::TheNeedle => self.hands_left -= self.round_hands - 1,
            Blind::TheManacle => self.hand_size -= 1,
            _ => {}
        }
        self.each_card(|c| c.update_debuff(blind));
    }

    fn draw_to_hand(&mut self, rng: &mut impl Rng) {
        while self.take_tag(&[TagKind::Juggle]).is_some() {
            self.hand_size += JUGGLE_CARDS as i32;
            self.extra_hand_size += JUGGLE_CARDS as i32;
        }
        if self.hand_limit() == 0 && self.hand.is_empty() {
            self.phase = Phase::Lost;
            return;
        }
        let acted = self.hands_played > 0 || self.discards_used > 0;
        let space =
            if self.blind_is(Blind::TheSerpent) && acted { 3 } else { self.hand_limit().saturating_sub(self.hand.len()) };
        self.draw(space, rng);
        self.fish_ready = false;
        self.phase = Phase::Hand;
        if self.hand.is_empty() {
            return self.refill_empty_hand(rng);
        }
        if self.blind_is(Blind::CeruleanBell) && !self.hand.iter().any(|c| c.forced) {
            let mut order: Vec<usize> = (0..self.hand.len()).collect();
            order.sort_by_key(|&i| self.hand[i].id);
            let i = order[rng.pick("cerulean_bell", order.len()) - 1];
            self.hand[i].forced = true;
        }
    }
    /// The hand is empty: draw again if the deck has cards, otherwise the run is lost
    fn refill_empty_hand(&mut self, rng: &mut impl Rng) {
        if self.deck.is_empty() { self.phase = Phase::Lost } else { self.draw_to_hand(rng) }
    }

    fn draw(&mut self, count: usize, rng: &mut impl Rng) {
        let count = count.min(self.deck.len());
        for _ in 0..count {
            let mut card = self.deck.pop().unwrap();
            card.face_down = match self.blind.map(|b| b.blind) {
                Some(Blind::TheWheel) => rng.roll("wheel") < WHEEL_CHANCE,
                Some(Blind::TheHouse) => self.hands_played == 0 && self.discards_used == 0,
                Some(Blind::TheMark) => card.is_face(),
                Some(Blind::TheFish) => self.fish_ready,
                _ => false,
            };
            card.hidden = card.face_down;
            card.could = if card.hidden { self.nothing_known() } else { 0 };
            self.hand.push(card);
        }
        self.known_bottom = self.known_bottom.min(self.deck.len());
        if count > 0 {
            sort_hand(&mut self.hand);
            guess::narrow(&mut self.hand);
        }
    }
    /// What a hidden card can be before looking at the sort orders. The player knows that The Mark hides only face cards
    pub fn nothing_known(&self) -> guess::Could {
        if self.blind_is(Blind::TheMark) { guess::FACES } else { guess::ANY }
    }

    /// Takes a set of cards out of the hand, returned from left to right
    fn take_from_hand(&mut self, set: CardSet) -> Vec<Card> {
        let mut out = vec![];
        let mut i = 0;
        self.hand.retain(|c| {
            let take = set >> i & 1 == 1;
            i += 1;
            if take {
                out.push(*c);
            }
            !take
        });
        out
    }
    /// Discards a set of cards; Purple Seals create Tarots. What was worked out about a hidden card is forgotten once it is discarded
    fn throw_away(&mut self, set: CardSet, rng: &mut impl Rng) {
        for card in self.take_from_hand(set) {
            if card.seal == Some(Seal::Purple) && !card.debuffed && self.consumables.len() < self.consumable_slots {
                let tarot = self.draw_tarot("Tarot8ba", rng);
                self.receive(tarot);
            }
            let could = if card.hidden { self.nothing_known() } else { 0 };
            self.discard.push(Card { face_down: false, could, ..card });
        }
    }
    fn release_forced(&mut self) {
        self.hand.iter_mut().for_each(|c| c.forced = false);
    }

    fn discard_cards(&mut self, set: CardSet, rng: &mut impl Rng) {
        self.release_forced();
        self.throw_away(set, rng);
        self.discards_left -= 1;
        self.discards_used += 1;
        self.draw_to_hand(rng);
    }

    /// Hand positions of the cards of one play, from left to right. Face-down cards take no part in the sorting, so the order gives nothing away
    pub fn play_positions(&self, set: CardSet) -> Vec<usize> {
        let at: Vec<usize> = positions(set).collect();
        let cards: Vec<Card> = at.iter().map(|&i| self.hand[i]).collect();
        play_order(&cards).into_iter().map(|i| at[i]).collect()
    }

    fn play(&mut self, set: CardSet, rng: &mut impl Rng) {
        self.release_forced();
        let places = self.play_positions(set);
        // Once a hidden card that was played is turned over, the player remembers whether the hidden cards still in hand were sorted before or after it
        places.iter().for_each(|&i| self.hand[i].reveal());
        guess::narrow(&mut self.hand);
        let mut played: Vec<Card> = places.into_iter().map(|i| self.hand[i]).collect();
        self.take_from_hand(set);
        for c in &mut played {
            c.played_this_ante = true;
            c.face_down = false;
        }
        self.hands_left -= 1;

        let mut blind = self.blind.expect("there is always a blind during a round");
        if blind.blind == Blind::TheFish {
            self.fish_ready = true;
        }
        if blind.blind == Blind::TheHook {
            let chosen = hook_discards(&self.hand, rng);
            self.events.push(Event::HookDiscarded(chosen.len()));
            let set = chosen.into_iter().fold(0, |s, i| s | 1 << i);
            self.throw_away(set, rng);
        }
        let mut planets = vec![];
        if self.has(Voucher::Observatory) {
            planets.extend(self.consumables.iter().filter_map(|c| match c {
                Consumable::Planet(p) => Some(*p),
                _ => None,
            }));
        }
        let table = Table { levels: &mut self.levels, blind: &mut blind, dollars: &mut self.dollars };
        let result = score(&played, &self.hand, &planets, self.most_played, table, rng);
        self.blind = Some(blind);
        self.times_played[result.hand as usize] += 1;
        self.visible[result.hand as usize] = true;
        self.last_hand = Some(result.hand);
        self.chips += result.total();
        self.total_hands_played += 1;
        self.hands_played += 1;
        let Score { hand, chips, mult, .. } = result;
        self.events.push(Event::HandScored { hand, chips, mult, score: result.total() });
        for (i, &card) in played.iter().enumerate() {
            if result.shattered >> i & 1 == 1 {
                self.events.push(Event::CardDestroyed(card));
            } else {
                self.discard.push(card);
            }
        }

        if self.chips >= self.target || self.hands_left < 1 { self.end_round(rng) } else { self.draw_to_hand(rng) }
    }

    fn end_round(&mut self, rng: &mut impl Rng) {
        let blind = self.blind.expect("there is always a blind during a round").blind;
        let is_boss = self.next_blind == Slot::Boss;
        if self.chips < self.target {
            self.phase = Phase::Lost;
            return;
        }
        if is_boss && self.ante == WIN_ANTE as i32 {
            self.phase = Phase::Won;
            return;
        }
        self.unused_discards += self.discards_left as u32;
        if is_boss {
            // with equal counts, the last one in iteration order
            self.most_played = HAND_PAIRS_ORDER.into_iter().max_by_key(|&h| self.times_played[h as usize]).unwrap();
        }
        for card in std::mem::take(&mut self.hand) {
            self.end_of_round_effect(&card);
            self.discard.push(Card { face_down: false, forced: false, ..card });
        }
        if is_boss {
            self.ante += 1;
        }
        self.deck.splice(0..0, self.discard.drain(..));
        if is_boss {
            self.voucher = Some(self.draw_voucher(false, rng));
            self.each_card(|c| c.played_this_ante = false);
        }
        self.hand_size -= std::mem::take(&mut self.extra_hand_size);
        if self.reroll_override.take().is_some() {
            self.update_reroll_cost();
        }

        // Payout. Gold Cards have already paid and count for the interest; the blind reward and the rest do not
        let mut income = BLIND_DOLLARS[blind as usize] + self.hands_left as i64;
        if is_boss {
            while self.take_tag(&[TagKind::Investment]).is_some() {
                income += INVESTMENT_DOLLARS;
            }
        }
        income += INTEREST_AMOUNT * (self.dollars.max(0) / 5).min(self.interest_cap / 5);
        if blind == Blind::TheManacle {
            self.hand_size += 1;
        }
        self.blind = None;
        self.each_card(|c| {
            c.debuffed = false;
            c.reveal();
        });

        self.shuffle_deck(Key::at("cashout", self.ante), rng);
        self.reset_counts();
        self.dollars += income;
        self.events.push(Event::BlindDefeated { blind, income });
        self.chips = 0.0;
        self.next_blind = match self.next_blind {
            Slot::Small => Slot::Big,
            Slot::Big => Slot::Boss,
            Slot::Boss => {
                self.skip_tags = [self.draw_tag(rng), self.draw_tag(rng)];
                self.boss = self.draw_boss(rng);
                self.boss_rerolled = false;
                Slot::Small
            }
        };
        self.open_shop(rng);
    }

    /// Gold Cards and Blue Seals still in hand when the round ends
    fn end_of_round_effect(&mut self, card: &Card) {
        if card.debuffed {
            return;
        }
        if let Some(e) = card.enhancement {
            let times = if card.seal == Some(Seal::Red) { 2 } else { 1 };
            self.dollars += times * ENHANCEMENT_HELD_DOLLARS[e as usize] as i64;
        }
        if card.seal == Some(Seal::Blue) && self.consumables.len() < self.consumable_slots {
            let hand = self.last_hand.expect("at least one hand was played before the round ends");
            let planet = Planet::ALL.into_iter().find(|&p| PLANET_HAND[p as usize] == hand).unwrap();
            self.create(Consumable::Planet(planet));
        }
    }

    // ------------------------------------------------------------ Shop

    fn update_reroll_cost(&mut self) {
        self.reroll_cost = self.reroll_override.unwrap_or(self.reroll_base) + self.reroll_increase;
    }

    fn open_shop(&mut self, rng: &mut impl Rng) {
        self.phase = Phase::Shop;
        if self.take_tag(&[TagKind::DSix]).is_some() {
            self.reroll_override = Some(0);
            self.update_reroll_cost();
        }
        self.fill_shop(rng);
        self.shop_vouchers.extend(self.voucher);
        for _ in 0..2 {
            let pack = self.draw_booster(rng);
            self.shop_packs.push(Offer::new(pack));
        }
        while self.take_tag(&[TagKind::Voucher]).is_some() {
            let v = self.draw_voucher(true, rng);
            self.shop_vouchers.push(v);
        }
        if self.take_tag(&[TagKind::Coupon]).is_some() {
            self.shop.iter_mut().for_each(|o| o.free = true);
            self.shop_packs.iter_mut().for_each(|o| o.free = true);
        }
    }
    fn fill_shop(&mut self, rng: &mut impl Rng) {
        while self.shop.len() < self.shop_slots {
            let item = self.draw_shop_item(rng);
            self.shop.push(Offer::new(item));
        }
    }
    fn clear_shop_cards(&mut self) {
        for o in std::mem::take(&mut self.shop) {
            if let Item::Consumable(c) = o.item {
                self.release(c);
            }
        }
    }

    /// Voucher effects, see PLAN section 7.3
    pub fn redeem(&mut self, v: Voucher, rng: &mut impl Rng) {
        use Voucher::*;
        self.vouchers |= 1 << v as u32;
        let extra = VOUCHER_EXTRA[v as usize];
        let n = extra as i32;
        match v {
            Overstock | OverstockPlus => {
                self.shop_slots += 1;
                if self.phase == Phase::Shop {
                    self.fill_shop(rng);
                }
            }
            TarotMerchant | TarotTycoon => self.tarot_rate = 4.0 * extra,
            PlanetMerchant | PlanetTycoon => self.planet_rate = 4.0 * extra,
            MagicTrick | Illusion => self.card_rate = extra,
            Hone | GlowUp => self.edition_rate = extra,
            ClearanceSale | Liquidation => self.discount = extra,
            SeedMoney | MoneyTree => self.interest_cap = extra as i64,
            CrystalBall => self.consumable_slots += 1,
            PaintBrush | Palette => self.hand_size += 1,
            RerollSurplus | RerollGlut => {
                self.reroll_base -= extra as i64;
                self.reroll_cost = (self.reroll_cost - extra as i64).max(0);
            }
            Grabber | NachoTong => self.change_hands(n),
            Wasteful | Recyclomancy => self.change_discards(n),
            Hieroglyph => {
                self.ante -= n;
                self.change_hands(-n);
            }
            Petroglyph => {
                self.ante -= n;
                self.change_discards(-n);
            }
            OmenGlobe | Telescope | Observatory | DirectorsCut | Retcon | Blank | Antimatter => {}
        }
    }
    fn change_hands(&mut self, n: i32) {
        self.round_hands += n;
        self.hands_left += n;
    }
    fn change_discards(&mut self, n: i32) {
        self.round_discards += n;
        self.discards_left = (self.discards_left + n).max(0);
    }

    // ------------------------------------------------------------ Packs

    fn open_pack(&mut self, booster: Booster, from_tag: bool, rng: &mut impl Rng) {
        let kind = BOOSTER_KIND[booster as usize];
        self.phase = Phase::Pack(kind);
        self.pack_choices = BOOSTER_CHOICES[booster as usize];
        self.pack_from_tag = from_tag;
        if self.phase.has_hand() {
            self.draw(self.hand_limit().saturating_sub(self.hand.len()), rng);
        }
        for i in 0..BOOSTER_SIZE[booster as usize] {
            let item = match kind {
                BoosterKind::Arcana if self.has(Voucher::OmenGlobe) && rng.roll("omen_globe") > 0.8 => {
                    Item::Consumable(self.draw_spectral("Spectralar2", rng))
                }
                BoosterKind::Arcana => Item::Consumable(self.draw_tarot("Tarotar1", rng)),
                BoosterKind::Spectral => Item::Consumable(self.draw_spectral("Spectralspe", rng)),
                BoosterKind::Standard => Item::Card(self.draw_standard_card(rng)),
                BoosterKind::Celestial => Item::Consumable(match self.telescope().filter(|_| i == 0) {
                    Some(p) => self.mark(Consumable::Planet(p)),
                    None => self.draw_planet("Planetpl1", rng),
                }),
                BoosterKind::Buffoon => unreachable!("the challenge bans Buffoon Packs"),
            };
            self.pack.push(item);
        }
    }
    /// Telescope: the planet of the most played hand type; with equal counts, the higher hand type
    fn telescope(&self) -> Option<Planet> {
        if !self.has(Voucher::Telescope) {
            return None;
        }
        let most = *self.times_played.iter().max()?;
        let hand = HandKind::ALL.into_iter().find(|&h| most > 0 && self.times_played[h as usize] == most)?;
        Planet::ALL.into_iter().find(|&p| PLANET_HAND[p as usize] == hand)
    }

    fn close_pack(&mut self, rng: &mut impl Rng) {
        for item in std::mem::take(&mut self.pack) {
            if let Item::Consumable(c) = item {
                self.release(c);
            }
        }
        self.pack_choices = 0;
        // Cards go to the bottom of the deck one by one, from left to right
        self.known_bottom += self.hand.len();
        self.deck.splice(0..0, self.hand.drain(..).rev());
        if self.pack_from_tag {
            self.phase = Phase::BlindSelect;
            self.run_blind_tags(rng);
        } else {
            self.phase = Phase::Shop;
        }
    }

    // ------------------------------------------------------------ Consumables

    fn mark(&mut self, c: Consumable) -> Consumable {
        self.in_play |= 1 << c.index();
        c
    }
    /// A consumable is gone. It still counts as in play while a slot holds another one of the same name
    fn release(&mut self, c: Consumable) {
        if !self.consumables.contains(&c) {
            self.in_play &= !(1 << c.index());
        }
    }
    fn create(&mut self, c: Consumable) {
        self.mark(c);
        self.receive(c);
    }
    /// A consumable created by an effect goes into a slot
    fn receive(&mut self, c: Consumable) {
        self.consumables.push(c);
        self.events.push(Event::ConsumableCreated(c));
    }
    fn free_slots(&self) -> usize {
        self.consumable_slots.saturating_sub(self.consumables.len())
    }

    fn use_consumable(&mut self, c: Consumable, targets: Targets, rng: &mut impl Rng) {
        match c {
            Consumable::Planet(p) => self.levels.0[PLANET_HAND[p as usize] as usize] += 1,
            Consumable::Tarot(t) => self.use_tarot(t, targets, rng),
            Consumable::Spectral(s) => self.use_spectral(s, targets, rng),
        }
        if !matches!(c, Consumable::Spectral(_)) {
            self.last_used = Some(c);
        }
        self.release(c);
        guess::narrow(&mut self.hand); // the player sees where turned or changed cards are now sorted
    }

    fn whole_hand(&self) -> CardSet {
        CardSet::MAX >> (64 - self.hand.len())
    }
    /// Destroys some cards in hand
    fn destroy(&mut self, set: CardSet) {
        for card in self.take_from_hand(set) {
            self.events.push(Event::CardDestroyed(card));
        }
    }
    fn add_to_hand(&mut self, card: Card) {
        self.hand.push(card);
        self.events.push(Event::CardAdded(card));
    }
    /// Changes some cards in hand, then decides again whether they are debuffed. Changing a card turns it over, or shows in the deck view, so a hidden card becomes public (MECHANICS, "What is visible")
    fn change_targets(&mut self, set: CardSet, mut f: impl FnMut(&mut Card)) {
        let blind = self.blind.map(|b| b.blind);
        for i in positions(set) {
            f(&mut self.hand[i]);
            self.hand[i].reveal();
            if let Some(b) = blind {
                self.hand[i].update_debuff(b);
            }
        }
    }

    fn use_tarot(&mut self, t: Tarot, targets: Targets, rng: &mut impl Rng) {
        let i = t as usize;
        match (t, targets) {
            (Tarot::Death, Targets::Ordered { change, copy_from }) => self.death(change as usize, copy_from as usize),
            (Tarot::Strength, Targets::Set(set)) => {
                self.change_targets(set, |c| c.rank = if c.rank == 14 { 2 } else { c.rank + 1 })
            }
            (Tarot::TheHangedMan, Targets::Set(set)) => self.destroy(set),
            (_, Targets::Set(set)) => {
                if let Some(e) = TAROT_ENHANCEMENT[i] {
                    self.change_targets(set, |c| c.enhance(e));
                }
                if let Some(suit) = TAROT_SUIT[i] {
                    self.change_targets(set, |c| c.suit = suit);
                }
            }
            (Tarot::TheHermit, _) => self.dollars += self.dollars.clamp(0, HERMIT_MAX),
            (Tarot::TheFool, _) => self.create(self.last_used.expect("checked by check_use")),
            (Tarot::TheEmperor, _) => {
                for _ in 0..self.free_slots().min(EMPEROR_CARDS as usize) {
                    let c = self.draw_tarot("Tarotemp", rng);
                    self.receive(c);
                }
            }
            (Tarot::TheHighPriestess, _) => {
                for _ in 0..self.free_slots().min(PRIESTESS_CARDS as usize) {
                    let c = self.draw_planet("Planetpri", rng);
                    self.receive(c);
                }
            }
            _ => {} // Temperance pays the sell value of the Jokers, which is always $0 here
        }
    }

    /// The left card becomes a copy of the right one; the two swap places first if needed
    fn death(&mut self, change: usize, copy_from: usize) {
        if change > copy_from {
            self.hand.swap(change, copy_from);
        }
        let (left, right) = (change.min(copy_from), change.max(copy_from));
        self.hand[right].reveal();
        let (old, source) = (self.hand[left], self.hand[right]);
        self.hand[left] = Card {
            id: old.id,
            origin: old.origin,
            face_down: old.face_down,
            forced: old.forced || source.forced,
            ..source
        };
    }

    fn use_spectral(&mut self, s: Spectral, targets: Targets, rng: &mut impl Rng) {
        const SUITS: [crate::card::Suit; 4] = {
            use crate::card::Suit::*;
            [Spades, Hearts, Diamonds, Clubs]
        };
        if let (Some(seal), Targets::Set(set)) = (SPECTRAL_SEAL[s as usize], targets) {
            return self.change_targets(set, |c| c.seal = Some(seal));
        }
        match (s, targets) {
            (Spectral::Aura, Targets::Set(set)) => {
                let edition = poll_edition(rng.roll("aura"), 25.0);
                self.change_targets(set, |c| c.edition = edition);
            }
            (Spectral::Cryptid, Targets::Set(set)) => {
                let source = &mut self.hand[set.trailing_zeros() as usize];
                source.reveal(); // the copies lie face up
                let source = *source;
                for _ in 0..CRYPTID_CARDS {
                    let id = self.new_id();
                    self.add_to_hand(Card { id, origin: source.suit, face_down: false, ..source });
                }
            }
            (Spectral::Sigil, _) => {
                let suit = SUITS[rng.pick("sigil", 4) - 1];
                self.change_targets(self.whole_hand(), |c| c.suit = suit);
            }
            (Spectral::Ouija, _) => {
                let rank = rng.pick("ouija", 13) as u8 + 1; // 2 to ace
                self.change_targets(self.whole_hand(), |c| c.rank = rank);
                self.hand_size -= 1;
            }
            (Spectral::Immolate, _) => {
                let mut order: Vec<usize> = (0..self.hand.len()).collect();
                order.sort_by_key(|&i| self.hand[i].id);
                rng.shuffle(&mut order, "immolate");
                let set = order.iter().take(IMMOLATE_CARDS as usize).fold(0, |s, i| s | 1 << i);
                self.destroy(set);
                self.dollars += IMMOLATE_DOLLARS;
            }
            (Spectral::Familiar | Spectral::Grim | Spectral::Incantation, _) => {
                let mut order: Vec<usize> = (0..self.hand.len()).collect();
                order.sort_by_key(|&i| self.hand[i].id);
                self.destroy(1 << order[rng.pick("random_destroy", order.len()) - 1]);
                let count = match s {
                    Spectral::Familiar => FAMILIAR_CARDS,
                    Spectral::Grim => GRIM_CARDS,
                    _ => INCANTATION_CARDS,
                };
                for _ in 0..count {
                    let (rank, key) = match s {
                        Spectral::Familiar => (rng.pick("familiar_create", 3) as u8 + 10, "familiar_create"),
                        Spectral::Grim => (14, "grim_create"),
                        _ => (rng.pick("incantation_create", 9) as u8 + 1, "incantation_create"),
                    };
                    let suit = SUITS[rng.pick(key, 4) - 1];
                    let mut card = Card::new(self.new_id(), suit, rank);
                    let mut choices = Enhancement::ALL.into_iter().filter(|&e| e != Enhancement::Stone);
                    card.enhancement = choices.nth(rng.pick("spe_card", Enhancement::ALL.len() - 1) - 1);
                    if let Some(b) = self.blind {
                        card.update_debuff(b.blind);
                    }
                    self.add_to_hand(card);
                }
            }
            _ => unreachable!("ruled out by check_use"),
        }
    }

    // ------------------------------------------------------------ Random generation

    fn new_id(&mut self) -> u32 {
        self.next_id += 1;
        self.next_id - 1
    }

    fn shuffle_deck(&mut self, key: impl Into<Key>, rng: &mut impl Rng) {
        self.deck.sort_by_key(|c| c.id);
        rng.shuffle(&mut self.deck, key);
        self.known_bottom = 0;
    }

    fn draw_tarot(&mut self, key: &'static str, rng: &mut impl Rng) -> Consumable {
        let i = pick_available(Key::at(key, self.ante), Tarot::ALL.len(), Tarot::Strength as usize, rng, |i| {
            !TAROT_BANNED[i] && self.is_absent(Consumable::Tarot(Tarot::ALL[i]))
        });
        self.mark(Consumable::Tarot(Tarot::ALL[i]))
    }
    fn draw_planet(&mut self, key: &'static str, rng: &mut impl Rng) -> Consumable {
        let i = pick_available(Key::at(key, self.ante), Planet::ALL.len(), Planet::Pluto as usize, rng, |i| {
            let known = !PLANET_SOFTLOCK[i] || self.times_played[PLANET_HAND[i] as usize] > 0;
            known && self.is_absent(Consumable::Planet(Planet::ALL[i]))
        });
        self.mark(Consumable::Planet(Planet::ALL[i]))
    }
    fn draw_spectral(&mut self, key: &'static str, rng: &mut impl Rng) -> Consumable {
        let i = pick_available(Key::at(key, self.ante), Spectral::ALL.len(), Spectral::Incantation as usize, rng, |i| {
            let s = Spectral::ALL[i];
            // The Soul and Black Hole never come from a normal draw (common_events.lua:2020)
            let special = matches!(s, Spectral::TheSoul | Spectral::BlackHole);
            !special && !SPECTRAL_BANNED[i] && self.is_absent(Consumable::Spectral(s))
        });
        self.mark(Consumable::Spectral(Spectral::ALL[i]))
    }
    fn is_absent(&self, c: Consumable) -> bool {
        self.in_play >> c.index() & 1 == 0
    }

    pub(crate) fn draw_voucher(&self, from_tag: bool, rng: &mut impl Rng) -> Voucher {
        let key = if from_tag { "Voucher_fromtag".into() } else { Key::at("Voucher", self.ante) };
        let i = pick_available(key, Voucher::ALL.len(), Voucher::Blank as usize, rng, |i| {
            let v = Voucher::ALL[i];
            !VOUCHER_BANNED[i]
                && !self.has(v)
                && !self.shop_vouchers.contains(&v)
                && VOUCHER_REQUIRES[i].is_none_or(|r| self.has(r))
        });
        Voucher::ALL[i]
    }
    fn draw_tag(&self, rng: &mut impl Rng) -> TagKind {
        let i = pick_available(Key::at("Tag", self.ante), TagKind::ALL.len(), TagKind::Handy as usize, rng, |i| {
            !TAG_BANNED[i] && TAG_MIN_ANTE[i] <= self.ante
        });
        TagKind::ALL[i]
    }
    /// Among the usable Bosses keep only those met least often, then draw evenly
    fn draw_boss(&mut self, rng: &mut impl Rng) -> Blind {
        let finale = self.ante >= 2 && self.ante % WIN_ANTE as i32 == 0;
        let mut choices: Vec<Blind> = BOSSES_BY_KEY
            .into_iter()
            .filter(|&b| {
                let i = b as usize;
                !BLIND_BANNED[i] && BLIND_SHOWDOWN[i] == finale && (finale || BLIND_MIN_ANTE[i] <= self.ante.max(1))
            })
            .collect();
        let least = choices.iter().map(|&b| self.bosses_used[b as usize]).min().unwrap();
        choices.retain(|&b| self.bosses_used[b as usize] == least);
        let boss = choices[rng.pick("boss", choices.len()) - 1];
        self.bosses_used[boss as usize] += 1;
        boss
    }

    fn draw_booster(&self, rng: &mut impl Rng) -> Booster {
        let weights = || Booster::ALL.into_iter().filter(|&b| !BOOSTER_BANNED[b as usize]).map(|b| (b, BOOSTER_WEIGHT[b as usize]));
        let total = weights().fold(0.0, |sum, (_, w)| sum + w);
        let poll = rng.roll(Key::at("shop_pack", self.ante)) * total;
        let mut sum = 0.0;
        for (b, w) in weights() {
            sum += w;
            if sum >= poll && sum - w <= poll {
                return b;
            }
        }
        unreachable!("the weights add up to at least the random value")
    }

    fn draw_front(&mut self, key: &'static str, rng: &mut impl Rng) -> Card {
        let (suit, rank) = CARDS_BY_KEY[rng.pick(Key::at(key, self.ante), CARDS_BY_KEY.len()) - 1];
        Card::new(self.new_id(), suit, rank)
    }
    fn draw_enhancement(&self, key: &'static str, rng: &mut impl Rng) -> Enhancement {
        Enhancement::ALL[rng.pick(Key::at(key, self.ante), Enhancement::ALL.len()) - 1]
    }

    /// One single card of the shop (UI_definitions.lua:745)
    fn draw_shop_item(&mut self, rng: &mut impl Rng) -> Item {
        let total = self.tarot_rate + self.planet_rate + self.card_rate;
        let poll = rng.roll(Key::at("cdt", self.ante)) * total;
        let illusion = self.has(Voucher::Illusion);
        let enhanced = illusion && rng.roll("illusion") > 0.6;
        if poll <= self.tarot_rate {
            return Item::Consumable(self.draw_tarot("Tarotsho", rng));
        }
        if poll <= self.tarot_rate + self.planet_rate {
            return Item::Consumable(self.draw_planet("Planetsho", rng));
        }
        let enhancement = enhanced.then(|| self.draw_enhancement("Enhancedsho", rng));
        let mut card = self.draw_front("frontsho", rng);
        card.enhancement = enhancement;
        if illusion && rng.roll("illusion") > 0.8 {
            let poll = rng.roll("illusion");
            card.edition = Some(match poll {
                p if p > 1.0 - 0.15 => Edition::Polychrome,
                p if p > 0.5 => Edition::Holo,
                _ => Edition::Foil,
            });
        }
        Item::Card(card)
    }

    /// One card of a Standard Pack (card.lua:1757)
    fn draw_standard_card(&mut self, rng: &mut impl Rng) -> Card {
        let enhanced = rng.roll(Key::at("stdset", self.ante)) > 0.6;
        let enhancement = enhanced.then(|| self.draw_enhancement("Enhancedsta", rng));
        let mut card = self.draw_front("frontsta", rng);
        card.enhancement = enhancement;
        card.edition = poll_edition(rng.roll(Key::at("standard_edition", self.ante)), self.edition_rate * 2.0);
        if rng.roll(Key::at("stdseal", self.ante)) > 1.0 - 0.02 * 10.0 {
            card.seal = Some(match rng.roll(Key::at("stdsealtype", self.ante)) {
                p if p > 0.75 => Seal::Red,
                p if p > 0.5 => Seal::Blue,
                p if p > 0.25 => Seal::Gold,
                _ => Seal::Purple,
            });
        }
        card
    }
}

/// Price of a Boss reroll; it is written in the original code (button_callbacks.lua:2785)
pub const BOSS_REROLL_COST: i64 = 10;
/// blind.lua:596
const WHEEL_CHANCE: f64 = 1.0 / 7.0;

/// Edition by probability, without Negative (common_events.lua:2055)
fn poll_edition(poll: f64, rate: f64) -> Option<Edition> {
    if poll > 1.0 - 0.006 * rate {
        Some(Edition::Polychrome)
    } else if poll > 1.0 - 0.02 * rate {
        Some(Edition::Holo)
    } else if poll > 1.0 - 0.04 * rate {
        Some(Edition::Foil)
    } else {
        None
    }
}

/// Draws evenly from n places; an unusable one is drawn again from another stream. If none is usable it returns `fallback`, but still draws once
fn pick_available(key: Key, n: usize, fallback: usize, rng: &mut impl Rng, ok: impl Fn(usize) -> bool) -> usize {
    if !(0..n).any(&ok) {
        rng.pick(key, 1);
        return fallback;
    }
    let mut i = rng.pick(key, n) - 1;
    let mut resample = 1;
    while !ok(i) {
        resample += 1;
        i = rng.pick(Key { resample, ..key }, n) - 1;
    }
    i
}
