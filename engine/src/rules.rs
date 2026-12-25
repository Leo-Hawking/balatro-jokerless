//! 从 `tables/*.json` 生成的数值和枚举，见 build.rs。

include!(concat!(env!("OUT_DIR"), "/rules.rs"));
