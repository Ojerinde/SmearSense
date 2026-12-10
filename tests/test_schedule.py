"""Training-schedule rescaling and the split of prediction work across GPUs."""
from smearsense.evaluate import assign
from smearsense.train_config import REF_ITERS_PER_EPOCH, iteration_settings


def test_reference_epoch_keeps_deim_values():
    s = iteration_settings(REF_ITERS_PER_EPOCH)
    assert s == {"warmup_iter": 2000, "ema_warmups": 1000, "ema_decay": 0.9999}


def test_short_epochs_keep_length_in_epochs():
    ipe = 125
    s = iteration_settings(ipe)
    # same number of epochs as DEIM: 2000/3696 epochs of warmup, a 10,000/3696-epoch EMA window
    assert abs(s["warmup_iter"] / ipe - 2000 / REF_ITERS_PER_EPOCH) < 1 / ipe
    window = 1 / (1 - s["ema_decay"])
    assert abs(window / ipe - 10_000 / REF_ITERS_PER_EPOCH) < 0.01
    assert window < 58 * ipe  # the averaging window is shorter than the run


def test_assign_balances_and_covers_every_job():
    jobs = [{"name": f"j{i}", "cost": c} for i, c in enumerate([90, 70, 40, 30, 20, 10])]
    parts = assign(jobs, 2)
    names = sorted(j["name"] for p in parts for j in p)
    assert names == sorted(j["name"] for j in jobs)
    loads = [sum(j["cost"] for j in p) for p in parts]
    assert max(loads) - min(loads) <= 10
    assert assign(jobs, 2) == parts  # deterministic across processes
