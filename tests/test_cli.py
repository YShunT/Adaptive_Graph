"""実行の入口の引数。"""

from __future__ import annotations

import pytest

from adaptive_graph import run
from baselines import run as baselines_run


def test_proposed_is_the_final_configuration():
    args = run.parse_args(["out"])
    assert args.seeds == [42, 43, 44, 45, 46]
    cfg = run.make_config(args)
    assert (cfg["embed_dim"], cfg["lam"], cfg["bottleneck"], cfg["init_top_k"]) == (8, 1.0, 4, 5)
    assert cfg["online"] == {"lr": 1e-3, "loss": "mae", "replay_size": 8, "buffer_size": 2016}


def test_proposed_smoke():
    args = run.parse_args(["out", "--smoke"])
    assert (args.first_year, args.last_year, args.limit_slots) == (2008, 2009, 1500)
    assert args.seeds == [42]
    assert run.make_config(args)["online"]["buffer_size"] == 200


@pytest.mark.parametrize("option", ["--lam", "--embed-dim", "--ablation", "--schedule"])
def test_ablation_options_are_not_in_src(option):
    """アブレーションの引数は提案手法の実行スクリプトにはない。"""
    with pytest.raises(SystemExit):
        run.parse_args(["out", option, "1"])


def test_baselines_defaults():
    args = baselines_run.parse_args(["out", "--smoke"])
    assert set(args.methods) == set(baselines_run.METHODS)
    cfg = baselines_run.make_config("online_an", args)
    assert cfg["pretrain"]["epochs"] == 2 and cfg["yearly"]["lr"] == 0.03
    assert baselines_run.make_config("pretrain", args)["yearly"] is None


@pytest.mark.parametrize("parse", [run.parse_args, baselines_run.parse_args])
def test_help_prints(parse, capsys):
    with pytest.raises(SystemExit) as exit_info:
        parse(["--help"])
    assert exit_info.value.code == 0
    assert "--seeds" in capsys.readouterr().out
