//! Training interface (PLAN section 9): state, random numbers, and the order in which the hand is listed.

use crate::action::{Action, CardSet, Targets};
use crate::card::Card;
use crate::game::{Illegal, Phase, Slot, State, positions};
use crate::guess::{self, Guess};
use crate::item::Consumable;
use crate::observe::Observation;
use crate::rng::{Fast, Key, Rng, Streams};
use crate::rules::*;

#[derive(Clone)]
pub enum Source {
    Original(Streams),
    Fast(Fast),
}
impl Rng for Source {
    fn roll(&mut self, key: impl Into<Key>) -> f64 {
        match self {
            Self::Original(r) => Rng::roll(r, key),
            Self::Fast(r) => r.roll(key),
        }
    }
    fn pick(&mut self, key: impl Into<Key>, n: usize) -> usize {
        match self {
            Self::Original(r) => Rng::pick(r, key, n),
            Self::Fast(r) => r.pick(key, n),
        }
    }
    fn shuffle<T>(&mut self, v: &mut [T], key: impl Into<Key>) {
        match self {
            Self::Original(r) => Rng::shuffle(r, v, key),
            Self::Fast(r) => r.shuffle(v, key),
        }
    }
}

#[derive(Clone, Debug)]
pub enum Seed {
    /// Fast random numbers for training
    Fast(u64),
    /// A seed of the original game; the result matches the original step by step
    Original(String),
}

/// A custom start. Anything left out is the same as in a normal run
#[derive(Clone, Debug, Default)]
pub struct Start {
    pub deck: Option<Vec<Card>>,
    /// Vouchers already bought. Hieroglyph and Petroglyph only keep their loss of a hand or discard; the starting Ante does not change
    pub vouchers: Vec<Voucher>,
    pub dollars: Option<i64>,
    pub levels: Vec<(HandKind, u32)>,
    pub consumables: Vec<Consumable>,
    /// The Ante whose Small Blind the run starts at. One Boss counts as already met for each earlier Ante
    pub ante: Option<i32>,
}

#[derive(Clone)]
pub struct Env {
    pub state: State,
    rng: Source,
    /// Orbital hand types that have been on screen: Ante and blind position
    orbital_seen: Vec<(i32, Slot)>,
}

fn mix(x: u64) -> u64 {
    (Fast(x).roll("") * (1u64 << 53) as f64) as u64
}

impl Env {
    pub fn new(seed: Seed, start: &Start, score_scale: f64) -> Result<Self, Illegal> {
        if !(score_scale > 0.0 && score_scale.is_finite()) {
            return Err(Illegal("score_scale must be a positive number"));
        }
        let mut rng = match seed {
            Seed::Fast(n) => Source::Fast(Fast(mix(n))),
            Seed::Original(text) => Source::Original(Streams::new(&text)),
        };
        let mut state = State::new(&mut rng);
        state.score_scale = score_scale;
        apply_start(&mut state, start, &mut rng)?;
        let mut env = Self { state, rng, orbital_seen: vec![] };
        env.note_orbital();
        Ok(env)
    }

    /// The real position of every card in hand: visible cards first, hidden cards last.
    /// Hidden cards are listed from high to low rank: a player who sorts the hand by rank sees that order
    pub fn order(&self) -> Vec<u8> {
        let hand = &self.state.hand;
        (0..hand.len()).filter(|&i| !hand[i].hidden).chain(guess::hidden(hand)).map(|i| i as u8).collect()
    }

    pub fn observe(&self) -> Observation {
        self.state.observe(&self.order())
    }

    /// All legal actions. Hand positions are counted as in `observe().hand`, and the order of the list does not give away hidden cards either
    pub fn legal_actions(&self) -> Vec<Action> {
        if !self.state.hand.iter().any(|c| c.hidden) {
            return self.state.legal_actions();
        }
        let mut shown = self.state.clone();
        shown.hand = self.order().into_iter().map(|i| self.state.hand[i as usize]).collect();
        shown.legal_actions()
    }

    /// An illegal action returns the reason and changes nothing
    pub fn step(&mut self, action: Action) -> Result<(), Illegal> {
        let action = self.to_state(action)?;
        self.state.step(action, &mut self.rng)?;
        self.note_orbital();
        Ok(())
    }

    /// Turns a position in `observe().hand` into the real one, that is, the place counted from the left on screen
    pub fn to_state(&self, action: Action) -> Result<Action, Illegal> {
        let order = self.order();
        let one = |i: u8| order.get(i as usize).copied().ok_or(Illegal("no such card in hand"));
        let set = |s: CardSet| positions(s).try_fold(0, |out, i| Ok(out | 1 << one(i as u8)?));
        let aim = |t: Targets| {
            Ok(match t {
                Targets::None => t,
                Targets::Set(s) => Targets::Set(set(s)?),
                Targets::Ordered { change, copy_from } => {
                    Targets::Ordered { change: one(change)?, copy_from: one(copy_from)? }
                }
            })
        };
        Ok(match action {
            Action::Play(s) => Action::Play(set(s)?),
            Action::Discard(s) => Action::Discard(set(s)?),
            Action::PickFromPack { index, targets } => Action::PickFromPack { index, targets: aim(targets)? },
            Action::UseConsumable { slot, targets } => Action::UseConsumable { slot, targets: aim(targets)? },
            other => other,
        })
    }

    fn note_orbital(&mut self) {
        for slot in [Slot::Small, Slot::Big] {
            let seen = (self.state.ante, slot);
            if self.state.orbital_shown(slot).is_some() && !self.orbital_seen.contains(&seen) {
                self.orbital_seen.push(seen);
            }
        }
    }

    /// The player has seen the Orbital hand type of this Ante and position
    pub fn orbital_known(&self, ante: i32, slot: Slot) -> bool {
        self.orbital_seen.contains(&(ante, slot))
    }

    /// Draws everything that cannot be seen again, including all future random numbers. `observe()` stays the same.
    ///
    /// Hidden cards in hand are drawn only from what the sort orders allow, every possibility equally likely.
    /// The result depends only on what is visible and on `seed`, never on what is really hidden, so a search cannot peek.
    /// Cards whose place at the bottom of the deck is public (hand cards returned after a pack in the same shop, newly bought cards) stay where they are.
    pub fn resample_hidden(&mut self, seed: u64) {
        let mut rng = Fast(mix(seed));
        let s = &mut self.state;

        // Collect the unseen cards and sort them by creation number to forget their old order. The gaps left by hidden cards stay as they are; only the card inside changes
        let mut pool = s.unseen();
        s.deck.truncate(s.known_bottom);
        let fill = |slot: &mut Card, c: Card| *slot = Card { hidden: true, face_down: slot.face_down, forced: slot.forced, could: slot.could, ..c };
        let at = guess::hidden(&s.hand);
        if !at.is_empty() {
            let guess = Guess::new(&s.hand, &at, &pool);
            let mut picked = guess.pick(rng.roll(""), |n| rng.pick("", n) - 1);
            at.iter().zip(&picked).for_each(|(&i, &j)| fill(&mut s.hand[i], pool[j]));
            picked.sort_unstable();
            for &j in picked.iter().rev() {
                pool.remove(j);
            }
        }
        rng.shuffle(&mut pool, "");
        let hidden: Vec<Card> = s.discard.extract_if(.., |c| c.hidden).collect(); // the order of the discard pile cannot be seen, so these always go to the end
        for mut slot in hidden {
            let i = pool.iter().rposition(|c| slot.could >> guess::kind(c) & 1 == 1).expect("the original hidden cards are all in the pool");
            fill(&mut slot, pool.remove(i));
            s.discard.push(slot);
        }
        s.deck.extend(pool);

        if !s.voucher_known() {
            s.voucher = Some(s.draw_voucher(false, &mut rng));
        }
        for row in 0..s.orbital.len() {
            for slot in [Slot::Small, Slot::Big, Slot::Boss] {
                if !self.orbital_seen.contains(&(s.orbital[row].0, slot)) {
                    s.orbital[row].1[slot as usize] = s.draw_orbital(&mut rng);
                }
            }
        }
        self.rng = Source::Fast(rng);
    }

    /// For tests: copy what another run has already shown the player
    #[doc(hidden)]
    pub fn copy_public_history(&mut self, other: &Self) {
        self.orbital_seen.clone_from(&other.orbital_seen);
    }

    /// Replaces the Boss of this Ante. Used in training to practise every Boss equally often, whatever Ante it normally appears in
    pub fn set_boss(&mut self, boss: Blind) -> Result<(), Illegal> {
        let s = &mut self.state;
        if !BOSSES_BY_KEY.contains(&boss) || BLIND_BANNED[boss as usize] {
            return Err(Illegal("not a usable Boss"));
        }
        if s.phase.is_over() || (s.blind.is_some() && s.next_blind == Slot::Boss) {
            return Err(Illegal("the Boss blind has already started"));
        }
        s.bosses_used[s.boss as usize] = s.bosses_used[s.boss as usize].saturating_sub(1);
        s.bosses_used[boss as usize] += 1;
        s.boss = boss;
        Ok(())
    }

    /// 1 for a win, otherwise 0
    pub fn reward(&self) -> u8 {
        (self.state.phase == Phase::Won) as u8
    }
}

fn apply_start(s: &mut State, start: &Start, rng: &mut Source) -> Result<(), Illegal> {
    for (i, v) in start.vouchers.iter().enumerate() {
        let ready = VOUCHER_REQUIRES[*v as usize].is_none_or(|r| start.vouchers.contains(&r));
        if VOUCHER_BANNED[*v as usize] || !ready || start.vouchers[..i].contains(v) {
            return Err(Illegal("voucher is banned, repeated, or missing its first tier"));
        }
    }
    if !start.vouchers.is_empty() {
        let ante = s.ante;
        // Buy in table order, so a first tier always comes before its second tier
        for v in Voucher::ALL.into_iter().filter(|v| start.vouchers.contains(v)) {
            s.redeem(v, rng);
        }
        s.ante = ante;
        s.voucher = Some(s.draw_voucher(false, rng));
    }
    if let Some(deck) = &start.deck {
        s.deck = deck.iter().zip(1..).map(|(c, id)| Card { id, ..*c }).collect();
        s.next_id = deck.len() as u32 + 1;
        rng.shuffle(&mut s.deck, "shuffle");
    }
    if let Some(dollars) = start.dollars {
        s.dollars = dollars;
    }
    if let Some(ante) = start.ante {
        if !(1..=WIN_ANTE as i32).contains(&ante) {
            return Err(Illegal("a run can only start at Ante 1 to 8"));
        }
        s.skip_to(ante, rng);
    }
    for &(hand, level) in &start.levels {
        if level < 1 {
            return Err(Illegal("the lowest hand level is 1"));
        }
        s.levels.0[hand as usize] = level;
    }
    if start.consumables.len() > s.consumable_slots {
        return Err(Illegal("more consumables than slots"));
    }
    for &c in &start.consumables {
        let ok = match c {
            Consumable::Tarot(t) => !TAROT_BANNED[t as usize],
            Consumable::Planet(_) => true,
            Consumable::Spectral(_) => false,
        };
        if !ok {
            return Err(Illegal("slots can only hold usable Tarot and Planet cards"));
        }
        s.consumables.push(c);
        s.in_play |= 1 << c.index();
    }
    Ok(())
}
