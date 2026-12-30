//! Monte Carlo (PLAN section 8.2): the fast random numbers used for training leave all probabilities unchanged.
//! All theoretical values are written by hand from the tables in PLAN and never read from the simulator, which would only prove itself right.

use crate::case::Gen;
use balatro_engine::action::{Action, CardSet, Targets};
use balatro_engine::card::{Card, Edition, Suit};
use balatro_engine::game::{Phase, Slot, State};
use balatro_engine::item::{Consumable, Item, Offer};
use balatro_engine::rng::{Fast, Rng, Streams};
use balatro_engine::rules::*;
use balatro_engine::score::{BlindState, Levels, Table, poker_hand, score};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::time::Instant;

/// 99.9% confidence interval
const Z: f64 = 3.2905;

/// How often each event happened, and things that count as an error if they happen even once
#[derive(Default)]
struct Tally {
    counts: BTreeMap<String, u64>,
    broken: BTreeMap<&'static str, u64>,
}
impl Tally {
    fn add(&mut self, key: &str) {
        self.many(key, 1);
    }
    fn many(&mut self, key: &str, n: u64) {
        match self.counts.get_mut(key) {
            Some(x) => *x += n,
            None => drop(self.counts.insert(key.into(), n)),
        }
    }
    /// Registers an invariant; a violation is counted when `ok` is false
    fn never(&mut self, name: &'static str, ok: bool) {
        *self.broken.entry(name).or_default() += !ok as u64;
    }
    fn get(&self, key: &str) -> u64 {
        self.counts.get(key).copied().unwrap_or(0)
    }
}

/// Runs on several threads with different random numbers and adds up the results
fn sample(jobs: u64, trials: u64, seed: u64, each: impl Fn(&mut Fast, &mut Tally) + Sync) -> Tally {
    let mut total = Tally::default();
    std::thread::scope(|scope| {
        let work = |j: u64| {
            let each = &each;
            move || {
                let mut rng = Fast((seed << 48) + (j << 40));
                let mut tally = Tally::default();
                (0..trials.div_ceil(jobs)).for_each(|_| each(&mut rng, &mut tally));
                tally
            }
        };
        let threads: Vec<_> = (0..jobs).map(|j| scope.spawn(work(j))).collect();
        for t in threads {
            let t = t.join().unwrap();
            t.counts.iter().for_each(|(k, n)| total.many(k, *n));
            t.broken.iter().for_each(|(k, n)| *total.broken.entry(k).or_default() += n);
        }
    });
    total
}

struct Report {
    text: String,
    failed: u64,
    minimum: u64,
}
impl Report {
    /// Compares a group of events. `expected` holds (key of the count, theoretical probability), `total` is the key of the denominator
    fn check(&mut self, title: &str, t: &Tally, total: &str, expected: &[(&str, f64)]) {
        let n = t.get(total);
        for (key, p) in expected {
            let hits = t.get(key);
            let got = hits as f64 / n as f64;
            let (ok, detail) = if *p == 0.0 {
                (hits == 0, "must be 0".to_string())
            } else {
                let half = Z * (got * (1.0 - got) / n as f64).sqrt();
                let limit = if *p < 0.01 { 0.05 } else { 0.02 };
                let worst = ((got - half) / p - 1.0).abs().max(((got + half) / p - 1.0).abs());
                (worst <= limit, format!("{:+.2}%, worst {:.2}%", (got / p - 1.0) * 100.0, worst * 100.0))
            };
            self.row(title, key, n, &format!("{:.4}%", p * 100.0), &format!("{:.4}%", got * 100.0), &detail, ok && n >= self.minimum);
        }
    }
    /// No other outcome with the same prefix may appear besides those listed
    fn only(&mut self, title: &str, t: &Tally, prefix: &str, count: usize) {
        let seen = t.counts.keys().filter(|k| k.starts_with(prefix)).count();
        self.row(title, &format!("{prefix}*: number of kinds"), 0, &count.to_string(), &seen.to_string(), "", seen == count);
    }
    /// A group of equally likely outcomes, `count` of them
    fn uniform(&mut self, title: &str, t: &Tally, total: &str, prefix: &str, count: usize) {
        self.only(title, t, prefix, count);
        let keys: Vec<&str> = t.counts.keys().filter(|k| k.starts_with(prefix)).map(|k| k.as_str()).collect();
        let expected: Vec<_> = keys.into_iter().map(|k| (k, 1.0 / count as f64)).collect();
        self.check(title, t, total, &expected);
    }
    fn invariants(&mut self, title: &str, t: &Tally) {
        for (name, n) in &t.broken {
            self.row(title, name, 0, "0 violations", &format!("{n}"), "", *n == 0);
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn row(&mut self, title: &str, key: &str, n: u64, want: &str, got: &str, detail: &str, ok: bool) {
        self.failed += !ok as u64;
        let n = if n == 0 { "—".into() } else { n.to_string() };
        let mark = if ok { "pass" } else { "**failed**" };
        writeln!(self.text, "| {title} | {key} | {n} | {want} | {got} | {detail} | {mark} |").unwrap();
    }
}

fn card(id: u32) -> Card {
    Card::new(id, Suit::ALL[id as usize % 4], 2 + (id % 13) as u8)
}
/// An empty shop and more than enough money
fn shop() -> State {
    let mut s = State::new(&mut Fast(0));
    s.phase = Phase::Shop;
    s.dollars = 1_000_000;
    s.deck.truncate(8);
    s
}
/// One card left in hand, and playing it wins
fn last_hand(ante: i32, slot: Slot) -> State {
    let mut s = State::new(&mut Fast(0));
    (s.phase, s.ante, s.next_blind) = (Phase::Hand, ante, slot);
    s.blind = Some(BlindState::new(s.upcoming(slot)));
    s.boss = Blind::TheHook;
    s.deck.clear();
    s.hand = vec![card(1)];
    s.target = 1.0;
    s.skip_tags = [TagKind::Handy; 2];
    s
}

fn pack(vouchers: &[Voucher], consumables: &[Consumable], b: Booster) -> State {
    let mut s = shop();
    for v in vouchers {
        s.redeem(*v, &mut Fast(0));
    }
    for c in consumables {
        s.in_play |= 1 << c.index();
        s.consumables.push(*c);
    }
    s.shop_packs = vec![Offer::new(b)];
    s
}
fn open(template: &State, rng: &mut Fast) -> State {
    let mut s = template.clone();
    s.step(Action::OpenPack(0), rng).unwrap();
    s
}
fn use_in_hand(c: Spectral, targets: Targets) -> impl Fn(&mut Fast) -> State + Sync {
    let mut template = State::new(&mut Fast(0));
    template.phase = Phase::Hand;
    template.blind = Some(BlindState::new(Blind::SmallBlind));
    template.hand = (0..2).map(card).collect();
    template.deck.clear();
    template.consumables = vec![Consumable::Spectral(c)];
    move |rng| {
        let mut s = template.clone();
        s.step(Action::UseConsumable { slot: 0, targets }, rng).unwrap();
        s
    }
}

fn single_events(r: &mut Report, n: u64, jobs: u64) {
    use Voucher::*;
    // ---- Single shop cards
    for (seed, title, vouchers, tarot) in [
        (1, "Single shop card", vec![], 1.0 / 2.0),
        (2, "With Tarot Merchant", vec![TarotMerchant], 9.6 / 13.6),
        (3, "With Tarot Tycoon", vec![TarotMerchant, TarotTycoon], 32.0 / 36.0),
    ] {
        let mut template = shop();
        vouchers.iter().for_each(|&v| template.redeem(v, &mut Fast(0)));
        let t = sample(jobs, n / 2, seed, |rng, t| {
            let mut s = template.clone();
            s.shop.clear();
            s.step(Action::Reroll, rng).unwrap();
            t.many("One shop card", s.shop.len() as u64);
            for o in &s.shop {
                t.add(match o.item {
                    Item::Consumable(Consumable::Tarot(_)) => "Tarot",
                    Item::Consumable(Consumable::Planet(_)) => "Planet",
                    _ => "Other",
                });
            }
            t.never("No duplicates in one shop", s.shop[0].item != s.shop[1].item);
        });
        r.check(title, &t, "One shop card", &[("Tarot", tarot), ("Planet", 1.0 - tarot), ("Other", 0.0)]);
        r.invariants(title, &t);
    }

    // ---- Kinds of packs. Spectral Packs are only 4.74%, so more draws are needed
    let template = last_hand(1, Slot::Small);
    let t = sample(jobs, (n as f64 / 0.0474 / 2.0 * 1.002) as u64, 4, |rng, t| {
        let mut s = template.clone();
        s.step(Action::Play(1), rng).unwrap();
        for o in &s.shop_packs {
            let kind = BOOSTER_KIND[o.item as usize];
            let kind_name = match kind {
                BoosterKind::Arcana => "Arcana pack",
                BoosterKind::Celestial => "Celestial pack",
                BoosterKind::Standard => "Standard pack",
                BoosterKind::Spectral => "Spectral pack",
                BoosterKind::Buffoon => "Buffoon pack",
            };
            t.add("Pack");
            t.add(kind_name);
            let key = o.item.key();
            let size = if key.contains("mega") { 2 } else { key.contains("jumbo") as usize };
            const SIZES: [[&str; 3]; 2] =
                [["Normal", "Jumbo", "Mega"], ["Normal Spectral pack", "Jumbo Spectral pack", "Mega Spectral pack"]];
            let spectral = kind == BoosterKind::Spectral;
            t.add(SIZES[spectral as usize][size]);
            if !spectral {
                t.add("First three kinds of pack");
            }
        }
    });
    // weights: 4+2+0.5 for each of the first three kinds, 0.6+0.3+0.07 for Spectral
    let all = 3.0 * 6.5 + 0.97;
    let kinds = [("Arcana pack", 6.5 / all), ("Celestial pack", 6.5 / all), ("Standard pack", 6.5 / all), ("Spectral pack", 0.97 / all), ("Buffoon pack", 0.0)];
    r.check("Kind of pack", &t, "Pack", &kinds);
    r.check("Size of the first three kinds of pack", &t, "First three kinds of pack", &[("Normal", 4.0 / 6.5), ("Jumbo", 2.0 / 6.5), ("Mega", 0.5 / 6.5)]);
    r.check("Size of Spectral packs", &t, "Spectral pack", &[("Normal Spectral pack", 0.6 / 0.97), ("Jumbo Spectral pack", 0.3 / 0.97), ("Mega Spectral pack", 0.07 / 0.97)]);

    // ---- What packs contain
    let held = [Consumable::Tarot(Tarot::Death), Consumable::Tarot(Tarot::TheHermit)];
    for (seed, title, b, held) in [
        (5, "Celestial pack", Booster::CelestialMega1, vec![]),
        (6, "Spectral pack", Booster::SpectralMega1, vec![]),
        (7, "Arcana pack, 2 Tarots in slots", Booster::ArcanaMega1, held.to_vec()),
    ] {
        let template = pack(&[], &held, b);
        let t = sample(jobs, n, seed, |rng, t| {
            let s = open(&template, rng);
            t.add("Packs opened");
            t.many("One pack card", s.pack.len() as u64);
            let mut seen = 0u64;
            for (i, item) in s.pack.iter().enumerate() {
                let Item::Consumable(c) = item else { unreachable!() };
                if i == 0 {
                    t.add(match c {
                        Consumable::Tarot(_) => c.key(),
                        Consumable::Planet(_) => c.key(),
                        Consumable::Spectral(_) => c.key(),
                    });
                }
                if *c == Consumable::Spectral(Spectral::BlackHole) {
                    t.add("Black Hole");
                }
                t.never("No duplicates in one pack", seen >> c.index() & 1 == 0);
                t.never("Cards in slots do not appear again", !held.contains(c));
                seen |= 1 << c.index();
            }
        });
        r.invariants(title, &t);
        r.check(title, &t, "One pack card", &[("Black Hole", 0.0)]);
        // the first card is uniform over the usable ones: 9 planets (3 more have not been played yet), 21 Tarots minus the 2 held, 15 Spectral cards
        let count = match b {
            Booster::CelestialMega1 => 9,
            Booster::ArcanaMega1 => 19,
            _ => 15,
        };
        r.uniform(&format!("{title}, first card"), &t, "Packs opened", "c_", count);
    }
    let template = pack(&[], &[], Booster::StandardMega1);
    let t = sample(jobs, n / 5, 8, |rng, t| {
        for item in open(&template, rng).pack {
            let Item::Card(c) = item else { unreachable!() };
            t.add("One pack card");
            if let Some(e) = c.enhancement {
                t.add("Enhanced");
                t.add(e.key());
            }
            match c.edition {
                Some(Edition::Foil) => t.add("Foil"),
                Some(Edition::Holo) => t.add("Holographic"),
                Some(Edition::Polychrome) => t.add("Polychrome"),
                None => {}
            }
            if let Some(s) = c.seal {
                t.add("With a seal");
                t.add(["Seal Gold", "Seal Red", "Seal Blue", "Seal Purple"][s as usize]);
            }
        }
    });
    let title = "Single Standard pack card";
    r.check(title, &t, "One pack card", &[("Enhanced", 0.4), ("Foil", 0.04), ("Holographic", 0.028), ("Polychrome", 0.012), ("With a seal", 0.2)]);
    r.only(title, &t, "m_", 8);
    let enhancements: Vec<_> = Enhancement::ALL.iter().map(|e| (e.key(), 0.05)).collect();
    r.check(title, &t, "One pack card", &enhancements);
    r.check(title, &t, "One pack card", &["Seal Gold", "Seal Red", "Seal Blue", "Seal Purple"].map(|k| (k, 0.05)));

    // ---- Probabilities in scoring
    let play = |cards: &[Card], rng: &mut Fast| {
        let (mut levels, mut blind, mut dollars) = (Levels::default(), BlindState::new(Blind::SmallBlind), 0);
        let table = Table { levels: &mut levels, blind: &mut blind, dollars: &mut dollars };
        let s = score(cards, &[], &[], HandKind::HighCard, table, rng);
        (s.mult, s.shattered.count_ones() as u64, dollars)
    };
    let plain = play(&[card(5)], &mut Fast(0)).0;
    let glass: Vec<Card> = (0..5).map(|i| Card { rank: 9, enhancement: Some(Enhancement::Glass), ..card(i) }).collect();
    let lucky = [Card { enhancement: Some(Enhancement::Lucky), ..card(5) }];
    let t = sample(jobs, n / 5, 9, |rng, t| {
        t.many("Scored Glass cards", 5);
        t.many("Breaks", play(&glass, rng).1);
    });
    r.check("Glass card", &t, "Scored Glass cards", &[("Breaks", 0.25)]);
    let t = sample(jobs, n, 10, |rng, t| {
        let (mult, _, dollars) = play(&lucky, rng);
        t.add("Scored Lucky cards");
        let (a, b) = (mult == plain + 20.0, dollars == 20);
        t.never("Lucky cards give only +20 Mult or $20", (a || mult == plain) && (b || dollars == 0));
        for (hit, key) in [(a, "+20 Mult"), (b, "$20"), (a && b, "Both together")] {
            if hit {
                t.add(key);
            }
        }
    });
    r.check("Lucky card", &t, "Scored Lucky cards", &[("+20 Mult", 0.2), ("$20", 1.0 / 15.0), ("Both together", 0.2 / 15.0)]);
    r.invariants("Lucky card", &t);

    // ---- The Wheel
    let mut template = State::new(&mut Fast(0));
    (template.boss, template.next_blind) = (Blind::TheWheel, Slot::Boss);
    template.deck.truncate(8);
    let t = sample(jobs, n / 8, 11, |rng, t| {
        let mut s = template.clone();
        s.step(Action::PlayBlind, rng).unwrap();
        t.many("Cards drawn", s.hand.len() as u64);
        t.many("Face down", s.hand.iter().filter(|c| c.face_down).count() as u64);
    });
    r.check("The Wheel", &t, "Cards drawn", &[("Face down", 1.0 / 7.0)]);

    // ---- Spectral cards
    let aura = use_in_hand(Spectral::Aura, Targets::Set(1));
    let t = sample(jobs, n, 12, |rng, t| {
        t.add("Uses");
        t.add(match aura(rng).hand[0].edition {
            Some(Edition::Foil) => "Foil",
            Some(Edition::Holo) => "Holographic",
            Some(Edition::Polychrome) => "Polychrome",
            None => "No edition",
        });
    });
    r.check("Aura", &t, "Uses", &[("Foil", 0.5), ("Holographic", 0.35), ("Polychrome", 0.15), ("No edition", 0.0)]);
    let sigil = use_in_hand(Spectral::Sigil, Targets::None);
    let t = sample(jobs, n, 13, |rng, t| {
        t.add("Uses");
        t.add(["Suit Spades", "Suit Hearts", "Suit Clubs", "Suit Diamonds"][sigil(rng).hand[0].suit as usize]);
    });
    r.uniform("Sigil", &t, "Uses", "Suit ", 4);
    let ouija = use_in_hand(Spectral::Ouija, Targets::None);
    let names: Vec<String> = (0..15).map(|r| format!("Rank {r}")).collect();
    let t = sample(jobs, n, 14, |rng, t| {
        t.add("Uses");
        t.add(&names[ouija(rng).hand[0].rank as usize]);
    });
    r.uniform("Ouija", &t, "Uses", "Rank ", 13);

    // ---- Start of a run and change of Ante
    let t = sample(jobs, n, 15, |rng, t| {
        let s = State::new(rng);
        t.add("Start of run");
        t.add(s.skip_tags[0].key());
        t.add(s.voucher.unwrap().key());
        t.add(s.boss.key());
        t.never("The first voucher is always tier 1", VOUCHER_REQUIRES[s.voucher.unwrap() as usize].is_none());
    });
    r.uniform("Tags in Ante 1", &t, "Start of run", "tag_", 10);
    r.uniform("First voucher", &t, "Start of run", "v_", 16);
    r.uniform("First Boss in Ante 1", &t, "Start of run", "bl_", 8);
    r.invariants("Start of run", &t);
    for (seed, title, ante, tags) in [(16, "Ante 2", 1, true), (17, "Ante 8", 7, false)] {
        let mut template = last_hand(ante, Slot::Boss);
        // with Overstock owned, no second-tier voucher other than Overstock Plus may appear
        template.vouchers = 1 << Overstock as u32;
        let t = sample(jobs, n, seed, |rng, t| {
            let mut s = template.clone();
            s.step(Action::Play(1), rng).unwrap();
            t.add("Ante change");
            let v = s.voucher.unwrap();
            t.never("Tier-2 vouchers require tier 1", v == OverstockPlus || VOUCHER_REQUIRES[v as usize].is_none());
            t.never("Owned vouchers do not appear again", v != Overstock);
            t.add(v.key());
            if tags { t.add(s.skip_tags[0].key()) } else { t.add(s.boss.key()) }
        });
        r.invariants(title, &t);
        r.uniform(&format!("{title} vouchers, owning Overstock"), &t, "Ante change", "v_", 16);
        if tags {
            r.uniform("Tags in Ante 2", &t, "Ante change", "tag_", 16);
        } else {
            r.uniform("Ante 8 Boss", &t, "Ante change", "bl_", 2);
        }
    }
    // no repeated Boss while finishing seven Antes in a row
    let template = last_hand(1, Slot::Boss);
    let t = sample(jobs, n / 7, 18, |rng, t| {
        let mut s = State::new(rng);
        let mut seen = 1u32 << s.boss as u32;
        for ante in 1..7 {
            let (boss, used) = (s.boss, s.bosses_used);
            s = State { ante, boss, bosses_used: used, ..template.clone() };
            s.step(Action::Play(1), rng).unwrap();
            t.never("No repeated Boss in the first seven Antes", seen >> s.boss as u32 & 1 == 0);
            seen |= 1 << s.boss as u32;
        }
    });
    r.invariants("Boss", &t);
}

// ---------------------------------------------------------------- Whole-game statistics

/// A fixed policy that looks only at visible things: play the best hand available, discard if it is too small, buy whatever is affordable
fn decide(s: &State) -> Action {
    let hand = &s.hand;
    match s.phase {
        Phase::BlindSelect => Action::PlayBlind,
        Phase::Hand => {
            let forced = hand.iter().enumerate().filter(|(_, c)| c.forced).fold(0, |x, (i, _)| x | 1 << i);
            let n = hand.len().min(12);
            let mut best = (f64::MIN, 0u64);
            for set in 1..1u64 << n {
                if set.count_ones() > 5 || set & forced != forced {
                    continue;
                }
                let (mut buffer, mut size) = ([hand[0]; 5], 0);
                for i in balatro_engine::game::positions(set) {
                    buffer[size] = hand[i];
                    size += 1;
                }
                let cards = &buffer[..size];
                let (kind, scoring) = poker_hand(cards);
                let i = kind as usize;
                let extra = (s.levels.0[i] - 1) as f64;
                let chips: f64 =
                    (0..cards.len()).filter(|j| scoring >> j & 1 == 1).map(|j| RANK_CHIPS[cards[j].rank as usize]).sum();
                let value = (HAND_S_CHIPS[i] + extra * HAND_L_CHIPS[i] + chips) * (HAND_S_MULT[i] + extra * HAND_L_MULT[i]);
                if value > best.0 {
                    best = (value, set);
                }
            }
            if best.1 == 0 {
                return Action::Play(forced);
            }
            let enough = best.0 >= (s.target - s.chips) / s.hands_left as f64;
            if s.discards_left > 0 && !enough {
                // discard cards that are not part of the best hand, starting from the right
                let mut drop: CardSet = forced;
                for i in (0..hand.len()).rev() {
                    if drop.count_ones() < 5 && best.1 >> i & 1 == 0 {
                        drop |= 1 << i;
                    }
                }
                if drop != 0 && drop.count_ones() <= 5 {
                    return Action::Discard(drop);
                }
            }
            Action::Play(best.1)
        }
        Phase::Shop => {
            let wanted = (0..s.shop_vouchers.len() as u8)
                .map(Action::BuyVoucher)
                .chain((0..s.shop.len() as u8).map(Action::BuyAndUse))
                .chain((0..s.shop_packs.len() as u8).map(Action::OpenPack));
            wanted.into_iter().find(|&a| s.check(a).is_ok()).unwrap_or(Action::LeaveShop)
        }
        _ => {
            for (i, item) in s.pack.iter().enumerate() {
                let index = i as u8;
                let targets = match item {
                    Item::Consumable(Consumable::Tarot(Tarot::Death)) => Targets::Ordered { change: 1, copy_from: 0 },
                    // only use cards that improve cards, never one that destroys them
                    Item::Consumable(Consumable::Tarot(Tarot::TheHangedMan)) => continue,
                    Item::Consumable(c) if c.targets().1 > 0 => Targets::Set((1 << c.targets().1) - 1),
                    _ => Targets::None,
                };
                let a = Action::PickFromPack { index, targets };
                if s.check(a).is_ok() {
                    return a;
                }
            }
            Action::SkipPack
        }
    }
}

const METRICS: [&str; 5] = ["Ante reached", "Rounds finished", "Money at the end", "Spectral packs seen", "Hands played"];
/// Result of one run: several numbers and the Ante reached (9 means a win)
fn whole_game(scale: f64, rng: &mut impl Rng) -> ([f64; 5], usize) {
    let mut s = State::new(rng);
    s.score_scale = scale;
    let mut spectral = 0;
    while !s.phase.is_over() {
        let before = s.phase;
        s.step(decide(&s), rng).unwrap();
        if s.phase == Phase::Shop && before == Phase::Hand {
            spectral += s.shop_packs.iter().filter(|o| BOOSTER_KIND[o.item as usize] == BoosterKind::Spectral).count();
        }
    }
    let reached = if s.phase == Phase::Won { 9 } else { s.ante.clamp(1, 8) as usize };
    let m = [reached as f64, s.round as f64, s.dollars as f64, spectral as f64, s.total_hands_played as f64];
    (m, reached)
}
#[derive(Default)]
struct Games {
    n: f64,
    sum: [f64; 5],
    squares: [f64; 5],
    reached: [f64; 10],
}
fn play_games(jobs: u64, games: u64, scale: f64, original: bool) -> Games {
    let mut total = Games::default();
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..jobs)
            .map(|j| {
                scope.spawn(move || {
                    let mut g = Games::default();
                    let mut rng = Fast((98 << 48) + (j << 40) + ((original as u64) << 39));
                    for _ in 0..games.div_ceil(jobs) {
                        let (m, reached) = if original {
                            let mut pick = Gen(Fast((rng.roll("") * 2f64.powi(53)) as u64));
                            let letters = b"123456789ABCDEFGHIJKLMNPQRSTUVWXYZ";
                            let seed: String = (0..8).map(|_| pick.one(letters) as char).collect();
                            whole_game(scale, &mut Streams::new(&seed))
                        } else {
                            whole_game(scale, &mut rng)
                        };
                        g.n += 1.0;
                        g.reached[reached] += 1.0;
                        for (i, x) in m.into_iter().enumerate() {
                            g.sum[i] += x;
                            g.squares[i] += x * x;
                        }
                    }
                    g
                })
            })
            .collect();
        for t in threads {
            let g = t.join().unwrap();
            total.n += g.n;
            (0..5).for_each(|i| (total.sum[i], total.squares[i]) = (total.sum[i] + g.sum[i], total.squares[i] + g.squares[i]));
            (0..10).for_each(|i| total.reached[i] += g.reached[i]);
        }
    });
    total
}
/// The limits (PLAN sets none; fixed before running), applied to the 99.9% confidence interval of the difference:
/// averages must lie within ±2%, the share of games that reach a given Ante within ±0.5 percentage points
fn whole_games(r: &mut Report, games: u64, jobs: u64) {
    // at ×0.05 the money varies a lot: 1 million games give an interval of ±1.6%, too wide to judge 2%, so more games are played
    for (scale, times) in [(1.0, 1), (0.25, 1), (0.05, 4)] {
        let games = games * times;
        let (fast, original) = (play_games(jobs, games, scale, false), play_games(jobs, games, scale, true));
        let title = format!("Target x{scale}");
        let n = fast.n as u64;
        for (i, name) in METRICS.iter().enumerate() {
            let stats = |g: &Games| {
                let mean = g.sum[i] / g.n;
                (mean, (g.squares[i] / g.n - mean * mean) / g.n)
            };
            let ((a, va), (b, vb)) = (stats(&fast), stats(&original));
            let worst = ((a - b).abs() + Z * (va + vb).sqrt()) / b.abs();
            let detail = format!("{:+.2}%, worst {:.2}%", (a / b - 1.0) * 100.0, worst * 100.0);
            r.row(&title, name, n, &format!("{b:.4}"), &format!("{a:.4}"), &detail, worst <= 0.02);
        }
        for k in 2..10 {
            let share = |g: &Games| g.reached[k..].iter().sum::<f64>() / g.n;
            let (a, b) = (share(&fast), share(&original));
            let worst = (a - b).abs() + Z * ((a * (1.0 - a) + b * (1.0 - b)) / fast.n).sqrt();
            let name = if k == 9 { "Won".into() } else { format!("Reached at least Ante {k}") };
            let detail = format!("worst {:.3} pp", worst * 100.0);
            r.row(&title, &name, n, &format!("{:.3}%", b * 100.0), &format!("{:.3}%", a * 100.0), &detail, worst <= 0.005);
        }
    }
}

/// Returns whether everything passed. The report is written to `output`
pub fn run(n: u64, games: u64, jobs: u64, output: Option<&std::path::Path>) -> bool {
    let start = Instant::now();
    let head = |last: &str| format!("| Item | Event | Count | {last} | Difference | Result |\n|---|---|---|---|---|---|---|\n");
    let mut events = Report { text: head("Theoretical | Measured"), failed: 0, minimum: n };
    single_events(&mut events, n, jobs);
    let seconds = start.elapsed().as_secs_f64();
    let mut whole = Report { text: head("Original RNG | Fast RNG"), failed: 0, minimum: 0 };
    whole_games(&mut whole, games, jobs);
    let failed = events.failed + whole.failed;
    let text = format!(
        "# Monte Carlo report\n\nGenerated by `balatro-diff --monte-carlo`; the method is in PLAN section 8.2. It shows that switching to the fast random numbers used for training leaves the probabilities unchanged.\n\n\
         - Result: {}\n- \"Worst\" is the end of the 99.9% confidence interval that lies further from the theoretical value.\n\n\
         ## Single events\n\nEach event is drawn at least {n} times. It passes if the worst difference is at most 2%, or 5% for probabilities below 1%.\n\n{}\n\
         ## Whole-game statistics\n\nThe same fixed policy plays at least {games} games with each source of random numbers. PLAN sets no limits for this part; these were fixed before running: \
         the worst difference may be at most 2% for averages and at most 0.5 percentage points for the share of games reaching each Ante.\n\n\
         In the first run all three settings used 1 million games, and only \"Target x0.05, money at the end\" failed: difference -0.61%, worst 2.21%. \
         The sample was too small; the confidence interval alone was ±1.6%. The limits were not changed. This setting was raised to 4 times as many games and everything was rerun with new random numbers. The results below are from the rerun.\n\n{}",
        if failed == 0 { "all passed".into() } else { format!("{failed} failed") },
        events.text,
        whole.text
    );
    match output {
        Some(path) => std::fs::write(path, &text).unwrap(),
        None => println!("{text}"),
    }
    println!("{failed} failed; single events {seconds:.0} s, total {:.0} s", start.elapsed().as_secs_f64());
    failed == 0
}
