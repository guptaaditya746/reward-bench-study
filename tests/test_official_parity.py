"""Our formulas against the official code, on random numbers.

Set OFFICIAL_REPO to a clone of allenai/reward-bench. Without it these tests are skipped. We read single functions from the
official files and run them, because the full package needs torch.
"""
import ast
import os
import pathlib
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pytest

import run_main
from reward_bench_study import metrics, position, stats

REPO = pathlib.Path(os.environ.get("OFFICIAL_REPO", "missing"))
pytestmark = pytest.mark.skipif(not REPO.is_dir(), reason="set OFFICIAL_REPO to compare with the official code")


def official(file, *names):
    space = {"np": np, "defaultdict": defaultdict, "Dict": Dict, "List": List, "Tuple": Tuple}
    tree = ast.parse((REPO / file).read_text(encoding="utf-8"))
    for node in tree.body:
        name = getattr(node, "name", None) or getattr(getattr(node, "targets", [None])[0], "id", None)
        if name in names:
            exec(compile(ast.Module([node], []), file, "exec"), space)
    return [space[n] for n in names]


class Rows(list):
    column_names = ()

    def add_column(self, *_):
        return self


def test_ties_score():
    _, score = official("rewardbench/utils.py", "_compute_prompt_stats", "process_single_model")
    rng = np.random.default_rng(0)
    for trial in range(200):
        rows = Rows()
        for number in range(int(rng.integers(1, 12))):
            for kind, right in (("ref", 1), ("tied", int(rng.integers(2, 6)))):
                wrong = int(rng.integers(1, 6))
                bonus = np.r_[np.full(right, rng.integers(0, 6)), np.zeros(wrong)]
                scores = rng.integers(0, 5, right + wrong) + bonus if trial % 2 else rng.normal(size=right + wrong) + bonus
                rows.append({"subset": "Ties", "id": f"{kind}:{number}", "num_correct": right, "scores": scores.tolist()})
        ours = metrics.v2_subsets(stats.shares(metrics.v2_cells(rows)))["Ties"]
        assert ours == pytest.approx(score(rows)[1], abs=1e-12)


def test_v1_sections():
    counts, mapping = official("rewardbench/constants.py", "EXAMPLE_COUNTS", "SUBSET_MAPPING")
    [sections] = official("rewardbench/utils.py", "calculate_scores_per_section")
    subsets = dict(zip(counts, np.random.default_rng(0).random(len(counts))))
    assert set(subsets) == set(metrics.V1_SUBSETS)
    assert metrics.v1_sections(subsets) == pytest.approx(sections(counts, mapping, subsets))


def test_places_of_the_correct_answer():
    [places] = official("rewardbench/random_utils.py", "generate_shuffle_positions")
    for seed in run_main.JUDGE_SEEDS:
        assert position.official_positions(1763, seed).tolist() == places(1763, seed)


def test_the_official_scripts_know_every_option_we_use(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["run_main.py"])
    run_main.main()
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("  $")]
    files = {"scripts/run_v2.py": "scripts/run_v2.py", "scripts/run_generative_v2.py": "scripts/run_generative_v2.py",
             "bin/rewardbench ": "rewardbench/rewardbench.py"}
    for mark, file in files.items():
        source, commands = (REPO / file).read_text(encoding="utf-8"), [x for x in lines if mark in x]
        assert commands
        for option in {w[2:] for c in commands for w in c.split() if w.startswith("--")}:
            assert f'"--{option}"' in source or f"\n    {option}: " in source, (file, option)
