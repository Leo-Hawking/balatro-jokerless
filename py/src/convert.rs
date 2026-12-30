//! Converts between engine types and Python objects. All names are the keys of the original.

use balatro_engine::action::{Action, Targets};
use balatro_engine::card::{Card, Edition, Suit};
use balatro_engine::game::{Event, Phase, Slot};
use balatro_engine::item::Consumable;
use balatro_engine::observe::{Face, Goods, Observation};
use balatro_engine::rules::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

type Object<'py> = Bound<'py, PyAny>;

pub fn error(text: impl Into<String>) -> PyErr {
    PyValueError::new_err(text.into())
}
fn name<'py>(py: Python<'py>, text: &str) -> Bound<'py, PyString> {
    PyString::intern(py, text)
}

pub fn suit_name(s: Suit) -> &'static str {
    ["Spades", "Hearts", "Clubs", "Diamonds"][s as usize]
}
pub fn edition_name(e: Edition) -> &'static str {
    ["foil", "holo", "polychrome"][e as usize]
}
fn phase_name(p: Phase) -> &'static str {
    match p {
        Phase::BlindSelect => "blind_select",
        Phase::Hand => "hand",
        Phase::Shop => "shop",
        Phase::Pack(BoosterKind::Arcana) => "tarot_pack",
        Phase::Pack(BoosterKind::Celestial) => "planet_pack",
        Phase::Pack(BoosterKind::Spectral) => "spectral_pack",
        Phase::Pack(BoosterKind::Standard) => "standard_pack",
        Phase::Pack(BoosterKind::Buffoon) => unreachable!("the challenge bans Buffoon Packs"),
        Phase::Won => "won",
        Phase::Lost => "lost",
    }
}

/// Finds an item by name; the error for an unknown one says what was asked for
pub fn find<T: Copy>(kind: &str, all: impl IntoIterator<Item = T>, key: impl Fn(T) -> &'static str, text: &str) -> PyResult<T> {
    all.into_iter().find(|&x| key(x) == text).ok_or_else(|| error(format!("unknown {kind}: {text}")))
}
pub fn consumable(text: &str) -> PyResult<Consumable> {
    find("consumable", Consumable::all(), Consumable::key, text)
}

// ------------------------------------------------------------ Cards

/// (suit, rank, enhancement, edition, seal, played this Ante, debuffed)
fn face<'py>(py: Python<'py>, f: &Face) -> PyResult<Object<'py>> {
    let some = |x: Option<&'static str>| x.map(|x| name(py, x));
    let t = (
        name(py, suit_name(f.suit)),
        f.rank,
        some(f.enhancement.map(Enhancement::key)),
        some(f.edition.map(edition_name)),
        some(f.seal.map(Seal::key)),
        f.played_this_ante,
        f.debuffed,
    );
    Ok(t.into_pyobject(py)?.into_any())
}
/// The later items can be left out, for example ("Spades", 14)
pub fn card(t: &Bound<'_, PyTuple>) -> PyResult<Card> {
    if !(2..=5).contains(&t.len()) {
        return Err(error("a card is written (suit, rank[, enhancement[, edition[, seal]]])"));
    }
    let text = |i: usize| -> PyResult<Option<String>> { if i < t.len() { t.get_item(i)?.extract() } else { Ok(None) } };
    let suit = find("suit", Suit::ALL, suit_name, &t.get_item(0)?.extract::<String>()?)?;
    let rank: u8 = t.get_item(1)?.extract()?;
    if !(2..=14).contains(&rank) {
        return Err(error("ranks go from 2 to 14, where 14 is the ace"));
    }
    let mut c = Card::new(0, suit, rank);
    c.enhancement = text(2)?.map(|k| find("enhancement", Enhancement::ALL, Enhancement::key, &k)).transpose()?;
    c.edition = text(3)?.map(|k| find("edition", Edition::ALL, edition_name, &k)).transpose()?;
    c.seal = text(4)?.map(|k| find("seal", Seal::ALL, Seal::key, &k)).transpose()?;
    Ok(c)
}

// ------------------------------------------------------------ Actions

pub fn action<'py>(py: Python<'py>, a: Action) -> PyResult<Object<'py>> {
    let plain = |n: &str| Ok((name(py, n),).into_pyobject(py)?.into_any());
    let with = |n: &str, i: u64| Ok((name(py, n), i).into_pyobject(py)?.into_any());
    let aimed = |n: &str, i: u8, t: Targets| {
        let n = name(py, n);
        Ok(match t {
            Targets::None => (n, i, py.None()).into_pyobject(py)?.into_any(),
            Targets::Set(set) => (n, i, set).into_pyobject(py)?.into_any(),
            Targets::Ordered { change, copy_from } => (n, i, (change, copy_from)).into_pyobject(py)?.into_any(),
        })
    };
    match a {
        Action::PlayBlind => plain("play_blind"),
        Action::SkipBlind => plain("skip_blind"),
        Action::RerollBoss => plain("reroll_boss"),
        Action::Play(set) => with("play", set),
        Action::Discard(set) => with("discard", set),
        Action::BuyCard(i) => with("buy_card", i as u64),
        Action::BuyAndUse(i) => with("buy_and_use", i as u64),
        Action::BuyVoucher(i) => with("buy_voucher", i as u64),
        Action::OpenPack(i) => with("open_pack", i as u64),
        Action::Reroll => plain("reroll"),
        Action::LeaveShop => plain("leave_shop"),
        Action::PickFromPack { index, targets } => aimed("pick", index, targets),
        Action::SkipPack => plain("skip_pack"),
        Action::UseConsumable { slot, targets } => aimed("use", slot, targets),
        Action::SellConsumable(i) => with("sell", i as u64),
    }
}

pub fn parse_action(t: &Bound<'_, PyTuple>) -> PyResult<Action> {
    let kind = t.get_item(0).map_err(|_| error("an action cannot be empty"))?;
    let kind = kind.cast::<PyString>()?.to_str()?;
    let count = |n: usize| if t.len() == n + 1 { Ok(()) } else { Err(error(format!("{kind} takes {n} arguments"))) };
    let plain = |a: Action| count(0).map(|_| a);
    let index = || count(1).and_then(|_| t.get_item(1)?.extract::<u8>());
    let set = || count(1).and_then(|_| t.get_item(1)?.extract::<u64>());
    let aimed = || {
        count(2)?;
        let aim = t.get_item(2)?;
        let targets = if aim.is_none() {
            Targets::None
        } else if let Ok(set) = aim.extract::<u64>() {
            Targets::Set(set)
        } else {
            let (change, copy_from) = aim.extract()?;
            Targets::Ordered { change, copy_from }
        };
        PyResult::Ok((t.get_item(1)?.extract::<u8>()?, targets))
    };
    match kind {
        "play_blind" => plain(Action::PlayBlind),
        "skip_blind" => plain(Action::SkipBlind),
        "reroll_boss" => plain(Action::RerollBoss),
        "play" => set().map(Action::Play),
        "discard" => set().map(Action::Discard),
        "buy_card" => index().map(Action::BuyCard),
        "buy_and_use" => index().map(Action::BuyAndUse),
        "buy_voucher" => index().map(Action::BuyVoucher),
        "open_pack" => index().map(Action::OpenPack),
        "reroll" => plain(Action::Reroll),
        "leave_shop" => plain(Action::LeaveShop),
        "pick" => aimed().map(|(index, targets)| Action::PickFromPack { index, targets }),
        "skip_pack" => plain(Action::SkipPack),
        "use" => aimed().map(|(slot, targets)| Action::UseConsumable { slot, targets }),
        "sell" => index().map(Action::SellConsumable),
        other => Err(error(format!("unknown action: {other}"))),
    }
}

// ------------------------------------------------------------ Events

pub fn event<'py>(py: Python<'py>, e: &Event) -> PyResult<Object<'py>> {
    let n = |text: &str| name(py, text);
    Ok(match e {
        Event::BlindStarted { blind, target } => (n("blind_started"), n(blind.key()), target).into_pyobject(py)?,
        Event::HandScored { hand, chips, mult, score } => {
            return Ok((n("hand_scored"), n(hand.key()), chips, mult, score).into_pyobject(py)?.into_any());
        }
        Event::BlindDefeated { blind, income } => (n("blind_defeated"), n(blind.key()), income).into_pyobject(py)?,
        Event::LevelChanged { hand, level } => (n("level_changed"), n(hand.key()), level).into_pyobject(py)?,
        Event::HookDiscarded(count) => return Ok((n("hook_discarded"), count).into_pyobject(py)?.into_any()),
        Event::CardAdded(c) => return Ok((n("card_added"), face(py, &c.into())?).into_pyobject(py)?.into_any()),
        Event::CardDestroyed(c) => return Ok((n("card_destroyed"), face(py, &c.into())?).into_pyobject(py)?.into_any()),
        Event::ConsumableCreated(c) => return Ok((n("consumable_created"), n(c.key())).into_pyobject(py)?.into_any()),
        Event::TagGained(t) => return Ok((n("tag_gained"), n(t.key())).into_pyobject(py)?.into_any()),
        Event::TagUsed(t) => return Ok((n("tag_used"), n(t.key())).into_pyobject(py)?.into_any()),
        Event::DollarsChanged(d) => return Ok((n("dollars_changed"), d).into_pyobject(py)?.into_any()),
        Event::Won => return Ok((n("won"),).into_pyobject(py)?.into_any()),
        Event::Lost => return Ok((n("lost"),).into_pyobject(py)?.into_any()),
    }
    .into_any())
}

// ------------------------------------------------------------ Observations

pub fn observation<'py>(py: Python<'py>, o: &Observation) -> PyResult<Bound<'py, PyDict>> {
    let n = |text: &'static str| name(py, text);
    let faces = |all: &[Face]| PyList::new(py, all.iter().map(|f| face(py, f)).collect::<PyResult<Vec<_>>>()?);
    let goods = |g: &Goods| match g {
        Goods::Card(f) => face(py, f),
        Goods::Consumable(c) => Ok(n(c.key()).into_any()),
    };
    let by_hand = |value: &dyn Fn(usize) -> u32| {
        let d = PyDict::new(py);
        for h in HandKind::ALL {
            d.set_item(n(h.key()), value(h as usize))?;
        }
        PyResult::Ok(d)
    };
    let hands = |has: &dyn Fn(usize) -> bool| {
        let list = HandKind::ALL.into_iter().filter(|&h| has(h as usize)).map(|h| n(h.key()));
        PyList::new(py, list.collect::<Vec<_>>())
    };

    let d = PyDict::new(py);
    macro_rules! put {
        ($($key:ident: $value:expr),* $(,)?) => { $( d.set_item(n(stringify!($key)), $value)?; )* };
    }
    put! {
        phase: n(phase_name(o.phase)),
        ante: o.ante,
        round: o.round,
        dollars: o.dollars,
        chips: o.chips,
        target: o.target,
        score_scale: o.score_scale,
        next_blind: n(match o.next_blind { Slot::Small => "Small", Slot::Big => "Big", Slot::Boss => "Boss" }),
        blinds: PyList::new(py, o.blinds.map(|b| n(b.key())))?,
        targets: PyList::new(py, o.targets)?,
        skip_tags: PyList::new(py, o.skip_tags.map(|t| n(t.key())))?,
        orbital: PyList::new(py, o.orbital.map(|h| h.map(|h| n(h.key()))))?,
        boss_rerolled: o.boss_rerolled,
        eye_used: hands(&|h| o.eye_used >> h & 1 == 1)?,
        mouth_hand: o.mouth_hand.map(|h| n(h.key())),
        hands_left: o.hands_left,
        discards_left: o.discards_left,
        hands_played: o.hands_played,
        discards_used: o.discards_used,
        round_hands: o.round_hands,
        round_discards: o.round_discards,
        hand_size: o.hand_size,
        extra_hand_size: o.extra_hand_size,
        maybe: PyList::new(py, o.maybe.iter().map(|v| faces(v)).collect::<PyResult<Vec<_>>>()?)?,
        deck_count: o.deck_count,
        unseen: faces(&o.unseen)?,
        discard: faces(&o.discard)?,
        discard_hidden: o.discard_hidden,
        levels: by_hand(&|h| o.levels.0[h])?,
        times_played: by_hand(&|h| o.times_played[h])?,
        visible_hands: hands(&|h| o.visible[h])?,
        most_played: n(o.most_played.key()),
        last_hand: o.last_hand.map(|h| n(h.key())),
        total_hands_played: o.total_hands_played,
        unused_discards: o.unused_discards,
        skips: o.skips,
        consumables: PyList::new(py, o.consumables.iter().map(|(c, sell)| (n(c.key()), sell)))?,
        consumable_slots: o.consumable_slots,
        last_used: o.last_used.map(|c| n(c.key())),
        voucher: o.voucher.map(|v| n(v.key())),
        reroll_cost: o.reroll_cost,
        shop_vouchers: PyList::new(py, o.shop_vouchers.iter().map(|(v, cost)| (n(v.key()), cost)))?,
        shop_packs: PyList::new(py, o.shop_packs.iter().map(|(p, cost)| (n(p.key()), cost)))?,
        pack_choices: o.pack_choices,
    }
    let (hand, forced) = (PyList::empty(py), PyList::empty(py));
    for (i, c) in o.hand.iter().enumerate() {
        hand.append(c.face.as_ref().map(|f| face(py, f)).transpose()?)?;
        if c.forced {
            forced.append(i)?;
        }
    }
    let used = PyDict::new(py);
    for b in Blind::ALL {
        if o.bosses_used[b as usize] > 0 {
            used.set_item(n(b.key()), o.bosses_used[b as usize])?;
        }
    }
    let owned = Voucher::ALL.into_iter().filter(|&v| o.vouchers >> v as u32 & 1 == 1).map(|v| n(v.key()));
    let shop = PyList::empty(py);
    for (g, cost) in &o.shop {
        shop.append((goods(g)?, cost))?;
    }
    let pack = PyList::empty(py);
    for g in &o.pack {
        pack.append(goods(g)?)?;
    }
    put! {
        hand: hand,
        forced: forced,
        bosses_used: used,
        vouchers: PyList::new(py, owned.collect::<Vec<_>>())?,
        tags: PyList::new(py, o.tags.iter().map(|t| (n(t.kind.key()), t.hand.map(|h| n(h.key())))))?,
        shop: shop,
        pack: pack,
    }
    Ok(d)
}
