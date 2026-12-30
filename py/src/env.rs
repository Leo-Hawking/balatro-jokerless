use crate::convert::{self, error};
use balatro_engine::env::{self, Seed, Start};
use balatro_engine::game::Illegal;
use balatro_engine::item::Consumable;
use balatro_engine::rules::*;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::hash::{BuildHasher, RandomState};

fn illegal(e: Illegal) -> PyErr {
    error(e.0)
}

/// One Jokerless run. Documented in balatro_jokerless.pyi
#[pyclass]
struct Env(env::Env);

fn create(seed: &Bound<'_, PyAny>, start_state: Option<&Bound<'_, PyDict>>, score_scale: f64) -> PyResult<env::Env> {
    let seed = if let Ok(text) = seed.extract::<String>() {
        let ok = (1..=8).contains(&text.len()) && text.bytes().all(|b| b.is_ascii_uppercase() || (b'1'..=b'9').contains(&b));
        if !ok {
            return Err(error("an original seed has 1 to 8 characters out of 1-9 and A-Z"));
        }
        Seed::Original(text)
    } else {
        Seed::Fast(seed.extract()?)
    };
    let start = start_state.map(start).transpose()?.unwrap_or_default();
    env::Env::new(seed, &start, score_scale).map_err(illegal)
}

fn start(d: &Bound<'_, PyDict>) -> PyResult<Start> {
    let mut out = Start::default();
    for (key, value) in d {
        match key.extract::<String>()?.as_str() {
            "deck" => {
                let cards: Vec<Bound<PyTuple>> = value.extract()?;
                out.deck = Some(cards.iter().map(convert::card).collect::<PyResult<_>>()?);
            }
            "vouchers" => {
                let keys: Vec<String> = value.extract()?;
                let one = |k: &String| convert::find("voucher", Voucher::ALL, Voucher::key, k);
                out.vouchers = keys.iter().map(one).collect::<PyResult<_>>()?;
            }
            "dollars" => out.dollars = Some(value.extract()?),
            "ante" => out.ante = Some(value.extract()?),
            "levels" => {
                for (hand, level) in value.cast::<PyDict>()? {
                    let hand = convert::find("hand type", HandKind::ALL, HandKind::key, &hand.extract::<String>()?)?;
                    out.levels.push((hand, level.extract()?));
                }
            }
            "consumables" => {
                let keys: Vec<String> = value.extract()?;
                out.consumables = keys.iter().map(|k| convert::consumable(k)).collect::<PyResult<_>>()?;
            }
            other => return Err(error(format!("unknown field in start_state: {other}"))),
        }
    }
    Ok(out)
}

#[pymethods]
impl Env {
    #[new]
    #[pyo3(signature = (seed, start_state=None, score_scale=1.0))]
    fn new(seed: &Bound<'_, PyAny>, start_state: Option<&Bound<'_, PyDict>>, score_scale: f64) -> PyResult<Self> {
        create(seed, start_state, score_scale).map(Self)
    }
    #[pyo3(signature = (seed, start_state=None, score_scale=1.0))]
    fn reset(&mut self, seed: &Bound<'_, PyAny>, start_state: Option<&Bound<'_, PyDict>>, score_scale: f64) -> PyResult<()> {
        self.0 = create(seed, start_state, score_scale)?;
        Ok(())
    }
    fn legal_actions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let all: PyResult<Vec<_>> = self.0.legal_actions().into_iter().map(|a| convert::action(py, a)).collect();
        PyList::new(py, all?)
    }
    fn step<'py>(&mut self, py: Python<'py>, action: &Bound<'py, PyTuple>) -> PyResult<(u8, bool, Bound<'py, PyList>)> {
        self.0.step(convert::parse_action(action)?).map_err(illegal)?;
        let events: PyResult<Vec<_>> = self.0.state.events.iter().map(|e| convert::event(py, e)).collect();
        Ok((self.0.reward(), self.0.state.phase.is_over(), PyList::new(py, events?)?))
    }
    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        convert::observation(py, &self.0.observe())
    }
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
    #[pyo3(signature = (seed=None))]
    fn resample_hidden(&mut self, seed: Option<u64>) {
        // without a seed, take a random number from the system, so that copies of one position all differ
        self.0.resample_hidden(seed.unwrap_or_else(|| RandomState::new().hash_one(0)));
    }
    fn set_boss(&mut self, key: &str) -> PyResult<()> {
        self.0.set_boss(convert::find("Boss", Blind::ALL, Blind::key, key)?).map_err(illegal)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Env>()?;
    let list = |keys: Vec<&'static str>| PyTuple::new(m.py(), keys);
    m.add("SUITS", list(balatro_engine::card::Suit::ALL.map(convert::suit_name).to_vec())?)?;
    m.add("EDITIONS", list(balatro_engine::card::Edition::ALL.map(convert::edition_name).to_vec())?)?;
    m.add("ENHANCEMENTS", list(Enhancement::ALL.map(Enhancement::key).to_vec())?)?;
    m.add("SEALS", list(Seal::ALL.map(Seal::key).to_vec())?)?;
    m.add("HANDS", list(HandKind::ALL.map(HandKind::key).to_vec())?)?;
    let allowed = |c: &Consumable| match *c {
        Consumable::Tarot(t) => !TAROT_BANNED[t as usize],
        Consumable::Planet(p) => !PLANET_BANNED[p as usize],
        Consumable::Spectral(s) => !SPECTRAL_BANNED[s as usize] && s != Spectral::BlackHole, // MECHANICS item 1
    };
    m.add("CONSUMABLES", list(Consumable::all().filter(allowed).map(Consumable::key).collect())?)?;
    m.add("VOUCHERS", list(Voucher::ALL.into_iter().filter(|&v| !VOUCHER_BANNED[v as usize]).map(Voucher::key).collect())?)?;
    m.add("TAGS", list(TagKind::ALL.into_iter().filter(|&t| !TAG_BANNED[t as usize]).map(TagKind::key).collect())?)?;
    m.add("PACKS", list(Booster::ALL.into_iter().filter(|&b| !BOOSTER_BANNED[b as usize]).map(Booster::key).collect())?)?;
    m.add("BOSSES", list(BOSSES_BY_KEY.into_iter().filter(|&b| !BLIND_BANNED[b as usize]).map(Blind::key).collect())?)
}
