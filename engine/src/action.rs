//! Actions, see docs/PLAN.md section 6.

/// Bit mask of hand positions. 64 bits, because The Serpent can push the hand past 8 cards.
pub type CardSet = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Targets {
    None,
    Set(CardSet),
    /// Death: the card at `change` becomes a copy of the one at `copy_from`
    Ordered { change: u8, copy_from: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    // Choosing a blind
    PlayBlind,
    SkipBlind,
    RerollBoss,
    // During a round
    Play(CardSet),
    Discard(CardSet),
    // In the shop
    BuyCard(u8),
    BuyAndUse(u8),
    BuyVoucher(u8),
    OpenPack(u8),
    Reroll,
    LeaveShop,
    // Inside a pack
    PickFromPack { index: u8, targets: Targets },
    SkipPack,
    // At any time
    UseConsumable { slot: u8, targets: Targets },
    SellConsumable(u8),
}
