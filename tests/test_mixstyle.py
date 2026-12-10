"""Recipe v2: MixStyle in the backbone (deim_plugin.py) and the config that selects it."""
import os
import sys
from pathlib import Path

import pytest

DEIM = os.environ.get("DEIM_ROOT")
CKPT = Path(__file__).resolve().parents[1] / "build" / "deps" / "deim_dfine_hgnetv2_s_coco_120e.pth"
pytestmark = pytest.mark.skipif(not DEIM, reason="set DEIM_ROOT to the DEIM repository")


def _plugin():
    sys.path.insert(0, str(Path(DEIM).resolve()))
    import engine  # noqa: F401
    from smearsense import deim_plugin as P
    return P


def test_mixstyle_keeps_shape_and_mixes_statistics():
    P = _plugin()
    import torch
    torch.manual_seed(0)
    x = torch.randn(4, 8, 16, 16) * torch.arange(1, 5).view(4, 1, 1, 1) + torch.arange(4).view(4, 1, 1, 1)
    y = P.mixstyle(x, p=1.0)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert not torch.allclose(y.std(dim=(2, 3)), x.std(dim=(2, 3)))  # styles changed
    # content is kept: each map is an affine function of itself, so its normalised form is unchanged
    norm = lambda t: (t - t.mean(dim=(2, 3), keepdim=True)) / t.std(dim=(2, 3), keepdim=True)
    assert torch.allclose(norm(y), norm(x), atol=1e-4)
    assert torch.equal(P.mixstyle(x, p=0.0), x)


def test_mixstyle_half_precision_and_gradient():
    P = _plugin()
    import torch
    x = (torch.randn(2, 4, 8, 8) * 300).half().requires_grad_()
    y = P.mixstyle(x, p=1.0)
    assert y.dtype == torch.float16 and torch.isfinite(y).all()
    y.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_backbone_is_hgnetv2_in_evaluation():
    P = _plugin()
    import torch
    from engine.backbone.hgnetv2 import HGNetv2
    kw = dict(name="B0", return_idx=[1, 2, 3], freeze_at=-1, freeze_norm=False, use_lab=True, pretrained=False)
    ref, mix = HGNetv2(**kw).eval(), P.HGNetv2MixStyle(**kw).eval()
    mix.load_state_dict(ref.state_dict(), strict=True)  # same parameters, same names
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        for a, b in zip(ref(x), mix(x)):
            assert torch.equal(a, b)
    mix.train()
    import random
    random.seed(1)  # the draw p = 0.5 is taken from Python's generator
    outs = mix(x)
    assert [o.shape for o in outs] == [o.shape for o in ref(x)]


@pytest.mark.skipif(not CKPT.exists(), reason="COCO checkpoint not in build/deps")
def test_v2_config_builds_and_loads_the_coco_checkpoint(tmp_path):
    _plugin()
    import torch
    from engine.core import YAMLConfig
    from smearsense.train_config import write_config
    cfg_path = write_config(tmp_path / "v2.yml", deim_root=Path(DEIM), held_out="nlm_bangladesh", roots=[str(tmp_path)],
                            output_dir=str(tmp_path / "out"), recipe="v2")
    cfg = YAMLConfig(str(cfg_path))
    cfg.yaml_cfg["HGNetv2MixStyle"]["pretrained"] = False  # no ImageNet download in a test
    model = cfg.model
    assert type(model.backbone).__name__ == "HGNetv2MixStyle"
    state = torch.load(CKPT, map_location="cpu")
    state = state.get("ema", {}).get("module") or state["model"]
    # the class heads differ from COCO's 80 classes and are skipped by DEIM's tuning load; the backbone must match
    backbone = {k[len("backbone."):]: v for k, v in state.items() if k.startswith("backbone.")}
    assert backbone
    model.backbone.load_state_dict(backbone, strict=True)


def test_v1_config_is_unchanged(tmp_path):
    from smearsense.train_config import make_config
    if not DEIM:
        pytest.skip("DEIM_ROOT not set")
    v1 = make_config(Path(DEIM), "nlm_bangladesh", [str(tmp_path)], str(tmp_path))
    assert v1["DEIM"] == {"backbone": "HGNetv2"} and "HGNetv2MixStyle" not in v1
    with pytest.raises(ValueError):
        make_config(Path(DEIM), "nlm_bangladesh", [str(tmp_path)], str(tmp_path), recipe="v3")


def test_v2_backbone_settings_equal_v1_as_fine_tuned(tmp_path):
    """v1's backbone section is fine-tuned with pretrained off (DEIM train.py); v2 must match it apart from the class."""
    from smearsense.train_config import make_config
    v1 = make_config(Path(DEIM), "nlm_bangladesh", [str(tmp_path)], str(tmp_path))
    v2 = make_config(Path(DEIM), "nlm_bangladesh", [str(tmp_path)], str(tmp_path), recipe="v2")
    import yaml
    base = yaml.safe_load(open(Path(DEIM) / "configs" / "base" / "dfine_hgnetv2.yml"))["HGNetv2"]
    v1_effective = {**base, **v1["HGNetv2"], "pretrained": False}  # what train.py sets when tuning
    assert v2["HGNetv2MixStyle"] == v1_effective
