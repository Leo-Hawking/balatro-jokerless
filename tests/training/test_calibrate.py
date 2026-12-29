"""取完平均以后校准价值头：估的和真的平均对得上，打分的部分不变。"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from training.calibrate import HEAD, gather, moved, shift  # noqa: E402
from training.crew import Crew  # noqa: E402
from training.encoding import DEVICE  # noqa: E402
from training.joint import Track, rollout  # noqa: E402
from training.models import PlayNet  # noqa: E402
from training.rewards import worths  # noqa: E402
from training.shopnet import ShopNet  # noqa: E402
from training.splits import train_root  # noqa: E402


def test_shift_by_hand():
    """按已知的常数造一批结果，定出来的就是那个常数；打过的底注不算。"""
    rng = np.random.default_rng(0)
    told = rng.uniform(0.05, 0.9, (200_000, 2))
    told[:50_000, 0] = 1.0
    true = (rng.random(told.shape) < moved(told, np.array([0.4, -0.7]))).astype(float)
    by = shift(told, true)
    assert np.abs(by - [0.4, -0.7]).max() < 0.03 and (moved(told, by)[:50_000, 0] == 1).all()


def test_only_the_value_head_moves():
    """改完输出的常数再过一遍网络：估的正好是算出来的那个数，每个选项的机会一点没变；估的平均和真的平均对上了。"""
    torch.manual_seed(0)
    play, shop = PlayNet(goal=8).to(DEVICE), ShopNet(goal=8).to(DEVICE)
    with torch.no_grad():
        for net in (play, shop):
            net.far.worth.copy_(torch.from_numpy(worths("exp1.5", 8)))
            for p in net.parameters():
                p.add_((torch.randn(p.shape) * 0.05).to(p))
    data = gather(play, shop, 3, 24, 1, seed=192, ease=0.02, workers=2)
    told, true, who = data["shop"]
    assert len(told) > 500 and len(np.unique(who)) == 24 and abs(told[:, 0].mean() - true[:, 0].mean()) > 0.01
    fair = moved(told, by := shift(told, true))
    for k in range(8):
        on = told[:, k] < 1
        assert not 0.02 < true[on, k].mean() < 0.98 or abs(fair[on, k].mean() - true[on, k].mean()) < 1e-3
    crew, tracks = Crew(3, 8, 2), (Track(2000), Track(4000))
    crew.start([(train_root(193, i), None, 0.02, 0) for i in range(8)])
    rollout(play, shop, crew, *tracks, 3, 0.0, 8)
    crew.close()
    with torch.no_grad():
        old = shop(tracks[1].states())
        shop.load_state_dict(shop.state_dict() | {HEAD: shop.state_dict()[HEAD] + torch.from_numpy(by).to(DEVICE).float()})
        new = shop(tracks[1].states())
    assert torch.equal(new.logp, old.logp) and np.abs(new.view.chance.cpu().numpy() - moved(old.view.chance.double().cpu().numpy(), by)).max() < 1e-4
