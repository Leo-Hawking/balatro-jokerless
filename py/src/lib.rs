mod convert;
mod env;

use balatro_engine::rng;
use pyo3::prelude::*;

/// 原版随机流，供对照测试使用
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
    /// 范围 1..=n
    fn pick(&mut self, key: &str, n: usize) -> usize {
        self.0.pick(key, n)
    }
    /// 返回 1..=n 洗牌后的排列
    fn shuffled(&mut self, key: &str, n: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (1..=n).collect();
        self.0.shuffle(&mut v, key);
        v
    }
}

#[pymodule]
fn balatro_rl(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Streams>()?;
    env::register(m)
}
