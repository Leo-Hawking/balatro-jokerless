//! 动作定义，见 docs/PLAN.md 第 6 节。

/// 手牌位置的位掩码。The Serpent 会让手牌超过 8 张，所以用 64 位。
pub type CardSet = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Targets {
    None,
    Set(CardSet),
    /// Death：`change` 变成 `copy_from` 的样子
    Ordered { change: u8, copy_from: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    // 选盲注
    PlayBlind,
    SkipBlind,
    RerollBoss,
    // 局内
    Play(CardSet),
    Discard(CardSet),
    // 商店
    BuyCard(u8),
    BuyAndUse(u8),
    BuyVoucher(u8),
    OpenPack(u8),
    Reroll,
    LeaveShop,
    // 开包
    PickFromPack { index: u8, targets: Targets },
    SkipPack,
    // 随时
    UseConsumable { slot: u8, targets: Targets },
    SellConsumable(u8),
}
