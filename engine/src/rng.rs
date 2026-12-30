use std::{collections::HashMap, f64::consts::PI};

/// Game rules take random numbers only through this interface. Each kind of event has its own key, named as in the original
pub trait Rng {
    /// [0,1)
    fn roll(&mut self, key: impl Into<Key>) -> f64;
    /// 1..=n
    fn pick(&mut self, key: impl Into<Key>, n: usize) -> usize;
    fn shuffle<T>(&mut self, v: &mut [T], key: impl Into<Key>);
}
impl Rng for Streams {
    fn roll(&mut self, key: impl Into<Key>) -> f64 { self.roll(&key.into().to_string()) }
    fn pick(&mut self, key: impl Into<Key>, n: usize) -> usize { self.pick(&key.into().to_string(), n) }
    fn shuffle<T>(&mut self, v: &mut [T], key: impl Into<Key>) { self.shuffle(v, &key.into().to_string()) }
}

/// Name of a stream: `<name><ante>_resample<count>`; the last two parts are optional. The fast generator does not need it, so the string is not built in advance
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key { pub name: &'static str, pub ante: Option<i32>, pub resample: u32 }
impl Key {
    pub fn at(name: &'static str, ante: i32) -> Self { Key { name, ante: Some(ante), resample: 0 } }
}
impl From<&'static str> for Key {
    fn from(name: &'static str) -> Self { Key { name, ante: None, resample: 0 } }
}
impl std::fmt::Display for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(self.name)?;
        if let Some(ante) = self.ante { write!(f, "{ante}")?; }
        if self.resample > 0 { write!(f, "_resample{}", self.resample)?; }
        Ok(())
    }
}

/// Fast random numbers for training (SplitMix64), one stream for everything; only the distribution matches the original
#[derive(Clone)]
pub struct Fast(pub u64);
impl Fast {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}
impl Rng for Fast {
    fn roll(&mut self, _: impl Into<Key>) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    fn pick(&mut self, key: impl Into<Key>, n: usize) -> usize { (self.roll(key) * n as f64) as usize + 1 }
    fn shuffle<T>(&mut self, v: &mut [T], key: impl Into<Key>) {
        let key = key.into();
        for i in (1..v.len()).rev() { let j = self.pick(key, i + 1) - 1; v.swap(i, j); }
    }
}

/// String → [0,1). Lua's `x % 1` equals x - floor(x).
pub fn pseudohash(s: &str) -> f64 {
    let mut num = 1.0f64;
    for (i, &b) in s.as_bytes().iter().enumerate().rev() {
        let x = (1.1239285023 / num) * b as f64 * PI + PI * (i + 1) as f64;
        num = x - x.floor();
    }
    num
}

/// math.random of LuaJIT 2.1 (Tausworthe, period 2^223)
pub struct LuaRandom([u64; 4]);
impl LuaRandom {
    pub fn new(mut d: f64) -> Self {
        let (mut r, mut u) = (0x1109_0601u32, [0u64; 4]);
        for x in &mut u {
            let m = 1u64 << (r & 255);
            r >>= 8;
            d = d * PI + std::f64::consts::E;
            *x = d.to_bits();
            if *x < m { *x += m; }
        }
        let mut g = LuaRandom(u);
        for _ in 0..10 { g.step(); }
        g
    }
    fn step(&mut self) -> u64 {
        const P: [(u32, u32, u32, u32); 4] =
            [(63, 31, 18, 45), (58, 19, 28, 30), (55, 24, 7, 48), (47, 21, 8, 39)];
        let mut r = 0;
        for (z, (k, q, s, t)) in self.0.iter_mut().zip(P) {
            *z = (((*z << q) ^ *z) >> t) ^ ((*z & (u64::MAX << (64 - k))) << s);
            r ^= *z;
        }
        r
    }
    /// math.random(), range [0,1)
    pub fn f64(&mut self) -> f64 {
        f64::from_bits((self.step() & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000) - 1.0
    }
    /// math.random(n), range 1..=n
    pub fn int(&mut self, n: usize) -> usize { (self.f64() * n as f64).floor() as usize + 1 }
}

/// All random streams of one run: one per key
#[derive(Clone)]
pub struct Streams { seed: String, hashed: f64, state: HashMap<String, f64> }
impl Streams {
    pub fn new(seed: &str) -> Self {
        Self { seed: seed.into(), hashed: pseudohash(seed), state: HashMap::new() }
    }
    /// Every stream used so far and its current value
    pub fn states(&self) -> impl Iterator<Item = (&str, f64)> { self.state.iter().map(|(k, v)| (k.as_str(), *v)) }
    pub fn seed_text(&self) -> &str { &self.seed }
    /// For the comparison tool: set the current value of a stream
    pub fn set(&mut self, key: &str, value: f64) { self.state.insert(key.into(), value); }
    /// Current value of a stream; None if it has not been used yet
    pub fn state(&self, key: &str) -> Option<f64> { self.state.get(key).copied() }
    /// The original's pseudoseed(key); each call moves this stream one step
    pub fn seed(&mut self, key: &str) -> f64 {
        let seed = &self.seed;
        let st = self.state.entry(key.into()).or_insert_with(|| pseudohash(&format!("{key}{seed}")));
        let x = 2.134453429141 + *st * 1.72431234;
        *st = format!("{:.13}", x - x.floor()).parse::<f64>().unwrap().abs();
        (*st + self.hashed) / 2.0
    }
    pub fn roll(&mut self, key: &str) -> f64 { LuaRandom::new(self.seed(key)).f64() }
    pub fn pick(&mut self, key: &str, n: usize) -> usize { LuaRandom::new(self.seed(key)).int(n) }
    /// The original's pseudoshuffle: sort by creation order first, then shuffle
    pub fn shuffle<T>(&mut self, v: &mut [T], key: &str) {
        let mut g = LuaRandom::new(self.seed(key));
        for i in (1..v.len()).rev() { let j = g.int(i + 1) - 1; v.swap(i, j); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A real run, BBBBBBB (Red Deck): 8 cards at the start, 5 drawn after playing 5, 4 drawn after discarding 4
    #[test]
    fn draws_match_real_run() {
        let mut deck: Vec<String> = "CDHS".chars()
            .flat_map(|s| "23456789AJKQT".chars().map(move |r| format!("{s}{r}")))
            .collect();
        Streams::new("BBBBBBB").shuffle(&mut deck, "nr1");
        deck.reverse(); // cards are drawn from the end of the pile
        let sorted = |v: &[String]| { let mut v = v.to_vec(); v.sort(); v.join(" ") };
        assert_eq!(sorted(&deck[0..8]), "C6 CA CQ D6 D7 DJ H3 S5");
        assert_eq!(sorted(&deck[8..13]), "C8 D8 H2 SJ ST");
        assert_eq!(sorted(&deck[13..17]), "C9 S3 S7 SK");
    }

    /// A real run, VEBROR8: Mega Arcana Pack = The Wheel of Fortune, The Sun, The Star, The Hanged Man, The Chariot (Tarots numbered 1 to 22)
    #[test]
    fn arcana_pack_matches_real_run() {
        let mut s = Streams::new("VEBROR8");
        let got: Vec<_> = (0..5).map(|_| s.pick("Tarotar11", 22)).collect();
        assert_eq!(got, [11, 20, 18, 13, 8]);
    }

    /// A real run, 7IDNRIV: the third card of the Mega Celestial Pack is Black Hole (the roll is above 0.997)
    #[test]
    fn black_hole_matches_real_run() {
        let mut s = Streams::new("7IDNRIV");
        let hit: Vec<_> = (0..5).map(|_| s.roll("soul_Planet1") > 0.997).collect();
        assert_eq!(hit, [false, false, true, false, false]);
    }

    /// A seed whose hash degenerates to NaN gives the same result every time
    #[test]
    fn nan_seed_is_constant() {
        let mut s = Streams::new("XEQH7CP9");
        assert!((0..52).all(|_| s.pick("erratic", 52) == 52));
    }
}
