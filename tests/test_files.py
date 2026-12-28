"""Reading files in the official format, the dry run, and the report. Everything here is made up."""
import json

import numpy as np
import pytest

import dashboard
import length_baseline
import run_main
import score_run
from reward_bench_study import made_up, scores


def v2_file(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "subset": [i["subset"] for i in items], "id": [i["id"] for i in items], "num_correct": [i["num_correct"] for i in items],
        "scores": [[[s] for s in i["scores"]] for i in items], "text": [["never kept"]] * len(items), "model": "made-up"}))


def test_load_v2_unpacks_nested_scores_and_drops_text(tmp_path):
    v2_file(tmp_path / "m.json", [{"subset": "Math", "id": "3", "num_correct": 1, "scores": [1.5, 0, 0, 0]}])
    assert scores.load_v2(tmp_path / "m.json") == [{"subset": "Math", "id": "3", "num_correct": 1, "scores": [1.5, 0, 0, 0]}]


def test_load_v1(tmp_path):
    row = {"subset": "hep-go", "id": 7, "scores_chosen": 2.0, "scores_rejected": [1.0], "prompt": "never kept"}
    (tmp_path / "m.jsonl").write_text(json.dumps(row) + "\n")
    assert scores.load_v1(tmp_path / "m.jsonl") == [{"subset": "hep-go", "id": "7", "num_correct": 1, "scores": [2.0, 1.0]}]


def test_lengths_are_joined_by_subset_and_id():
    benchmark = [{"subset": "Math", "id": "1", "lengths": [1, 2]}, {"subset": "Focus", "id": "1", "lengths": [3, 4]}]
    scored = [{"subset": "Focus", "id": "1", "scores": [0, 0]}, {"subset": "Math", "id": "1", "scores": [0, 0]},
              {"subset": "Math", "id": "9", "scores": [0, 0]}]
    joined, left_out = scores.add_lengths(scored, benchmark)
    assert [i["lengths"] for i in joined] == [[3, 4], [1, 2]] and left_out == 1
    assert scores.add_lengths([scored[1]] * 2, benchmark) == ([], 2)  # a repeated id is not a certain match


def test_benchmark_file(tmp_path):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    pq.write_table(pa.table({"subset": ["Math"], "id": ["1"], "chosen": [["four"]], "rejected": [["a", "bb", "ccc"]]}),
                   tmp_path / "v2.parquet")
    [row] = scores.benchmark_items(tmp_path / "v2.parquet", 2)
    assert row == {"subset": "Math", "id": "1", "num_correct": 1, "lengths": [4, 1, 2, 3]}


def test_dry_run_is_the_default_and_touches_nothing(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("a dry run must not start or download anything")
    monkeypatch.setattr(run_main.subprocess, "run", forbidden)
    monkeypatch.setattr(run_main.urllib.request, "urlretrieve", forbidden)
    monkeypatch.setattr(run_main.urllib.request, "urlopen", forbidden)
    monkeypatch.setattr("sys.argv", ["run_main.py", "--work", str(tmp_path / "work")])
    run_main.main()
    text = capsys.readouterr().out
    assert text.startswith("DRY RUN") and not (tmp_path / "work").exists()
    for model, revision, *_ in run_main.REWARD_MODELS.values():
        assert f"--model {model} --revision {revision}" in text
    assert run_main.CODE["commit"] in text
    # without --do_not_save the official scripts try to upload to the official results page
    official_v2 = [x for x in text.splitlines() if "scripts/run_v2.py" in x or "scripts/run_generative_v2.py" in x]
    assert len(official_v2) == 5 + 2 * 4 and all("--do_not_save" in x for x in official_v2)


def test_a_failed_model_does_not_stop_the_others(tmp_path):
    runner = run_main.Runner(tmp_path, dry=False)

    def fails(target):
        raise OSError("out of memory")
    runner.step(tmp_path / "a.json", fails)
    runner.step(tmp_path / "b.json", lambda target: target.write_text("{}"))
    assert runner.failed == ["a.json"] and (tmp_path / "b.json").exists()


def test_dashboard_gets_one_point_per_step(tmp_path):
    class Run:
        rows = []

        def log(self, row):
            self.rows.append(row)

    def fails(target):
        raise OSError("out of memory")
    runner = run_main.Runner(tmp_path, dry=False)
    runner.progress = dashboard.Progress(Run())
    runner.step(tmp_path / "a.json", fails)
    runner.step(tmp_path / "b.json", lambda target: target.write_text("{}"))
    runner.step(tmp_path / "b.json", fails)  # done before: no new point
    assert [(r["steps_finished"], r["steps_failed"]) for r in Run.rows] == [(0, 1), (1, 1)]


@pytest.mark.parametrize("numbers, expected", [
    (np.linspace(0.08, 0.12, 99), "yes"), (np.linspace(-0.12, -0.08, 99), "yes, but the other way round"),
    (np.linspace(-0.02, 0.03, 99), "small"), (np.linspace(0.01, 0.04, 99), "small"),
    (np.linspace(-0.02, 0.12, 99), "not clear"), (np.linspace(0.01, 0.08, 99), "not clear")])
def test_verdict(numbers, expected):
    assert score_run.verdict((float(numbers.mean()), numbers), planned=5) == expected


def test_both_length_tests_must_agree():
    assert score_run.length_verdict("yes", "yes") == "yes"
    assert score_run.length_verdict("yes", "small").startswith("not clear")


def test_report_on_made_up_scores(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    items = made_up.prompts(40)
    monkeypatch.setattr(length_baseline, "get_file", lambda version: version)
    monkeypatch.setattr(scores, "benchmark_items", lambda path, version: items)
    v2_file(tmp_path / "scores/rm_v2/qwen3-0.6b.json", made_up.score(items, 1.0, 2.0))
    v2_file(tmp_path / "scores/rm_v2/qwen3-8b.json", made_up.score(items, 3.0, 0.0))
    for seed in (0, 1):
        places = score_run.position.official_positions(len(items), seed)
        rows = {"subset": [i["subset"] for i in items], "id": [i["id"] for i in items], "results": (places == 0).tolist()}
        path = tmp_path / f"scores/judge/likes-a-seed{seed}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(rows))
    data = score_run.report(tmp_path / "scores", tmp_path / "out", real=False)
    assert data["what"].startswith("SMOKE TEST")
    assert data["stages"]["rm_v2"]["qwen3-0.6b"]["length"]["verdict"] == "yes"
    assert data["length_gap_0.6b_minus_8b"]["ci95"][0] > 0
    assert data["stages"]["judge"]["likes-a"]["first_place_effect"]["value"] == 1
    sent = {name: numbers for name, _, numbers in dashboard.totals(data)}
    assert set(sent) == {"rm_v2: qwen3-0.6b", "rm_v2: qwen3-8b", "judge: likes-a"}
    assert sent["rm_v2: qwen3-0.6b"]["verdict"] == "yes" and sent["judge: likes-a"]["first_place_effect"] == 1
    assert all(isinstance(v, (int, float)) or k == "verdict" for numbers in sent.values() for k, v in numbers.items())
    assert "never kept" not in (tmp_path / "out/summary.json").read_text()
    assert (tmp_path / "out/length_gap.png").exists()


def test_only_the_health_check_uses_the_cpu_helper():
    source = (run_main.ROOT / "scripts/run_main.py").read_text(encoding="utf-8")
    before, inside = source.split("def smoke(work):")
    inside, after = inside.split("def main():")
    assert "scripts/cpu_only" in inside and "scripts/cpu_only" not in before + after
