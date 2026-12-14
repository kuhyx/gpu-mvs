import runpy
import sys

import pytest

from gpu_mvs import cli
from gpu_mvs.ply import read_ply


def test_info_lists_adapters(capsys):
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert "Vulkan" in out and "selected: " in out


def test_synth_then_dense_end_to_end(tmp_path, capsys):
    folder = tmp_path / "room"
    assert cli.main(["synth", str(folder), "--views", "6", "--points", "6000", "--seed", "0"]) == 0
    assert "wrote 6 views" in capsys.readouterr().out
    out = tmp_path / "out"
    args = ["dense", str(folder / "sparse"), str(folder / "images"), str(out)]
    assert cli.main([*args, "--max-size", "0", "--iterations", "4", "--samples", "3"]) == 0
    captured = capsys.readouterr()
    assert "fused.ply" in captured.out
    assert "gpu:" in captured.err  # progress lines go to stderr
    assert (out / "cache").is_dir() and len(read_ply(out / "fused.ply")[0]) > 0


def test_dense_options_and_quiet(monkeypatch, tmp_path, capsys):
    seen = {}

    def fake_run(sparse, images, out, opts, log):
        seen["opts"] = opts
        log("progress")
        return {"points": 7, "fused_views": 2, "seconds": {"total": 0.5}}

    monkeypatch.setattr(cli, "run_dense", fake_run)
    base = ["dense", "s", "i", str(tmp_path)]
    assert cli.main([*base, "--max-size", "0", "--cost-max", "0.3", "--min-views", "3"]) == 0
    opts = seen["opts"]
    assert opts.max_size is None and opts.cost_max == 0.3 and opts.fusion.min_views == 3
    assert "progress" in capsys.readouterr().err
    assert cli.main([*base, "--quiet", "--adapter", "llvmpipe"]) == 0
    captured = capsys.readouterr()
    assert captured.err == "" and "7 points from 2 views" in captured.out
    assert seen["opts"].max_size == 2000 and seen["opts"].adapter == "llvmpipe"
    assert seen["opts"].job_ms is None  # whole-image GPU jobs by default
    assert cli.main([*base, "--quiet", "--paced"]) == 0
    assert seen["opts"].job_ms == cli.JOB_MS
    assert cli.main([*base, "--quiet", "--job-ms", "4"]) == 0
    assert seen["opts"].job_ms == 4.0


def test_a_command_is_required(capsys):
    with pytest.raises(SystemExit):
        cli.main([])


def test_python_dash_m_runs_the_cli(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gpu-mvs", "info"])
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("gpu_mvs", run_name="__main__")
    assert stop.value.code == 0
    assert "selected: " in capsys.readouterr().out
