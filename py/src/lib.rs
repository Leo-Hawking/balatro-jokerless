mod convert;
mod env;

use balatro_engine::rng;
use pyo3::prelude::*;

/// The random streams of the original, for the comparison tests
#[pyclass]
struct Streams(rng::Streams);

#[pymethods]
impl Streams {
    #[new]
    fn new(seed: &str) -> Self {
        Self(rng::Streams::new(seed))
    }
    fn seed(&mut self, key: &str) -> f64 {
        self.0.seed(key)
    }
    fn roll(&mut self, key: &str) -> f64 {
        self.0.roll(key)
    }
    /// Range 1..=n
    fn pick(&mut self, key: &str, n: usize) -> usize {
        self.0.pick(key, n)
    }
    /// Returns 1..=n in shuffled order
    fn shuffled(&mut self, key: &str, n: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (1..=n).collect();
        self.0.shuffle(&mut v, key);
        v
    }
}

#[pymodule]
fn balatro_jokerless(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Streams>()?;
    env::register(m)
}
