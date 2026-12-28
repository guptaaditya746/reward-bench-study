"""The main run: score reward models and judges with the OFFICIAL RewardBench package, pinned to one commit.

    python scripts/run_main.py                 # dry run: only print what would happen (default)
    python scripts/run_main.py --smoke         # CPU health check: official scripts with a tiny random model, 10 prompts
    python scripts/run_main.py --run           # everything: published scores, reward models, judges, report
    python scripts/run_main.py --run --stages published        # no GPU: only scores that others have published
    python scripts/run_main.py --run --only qwen3-0.6b         # one model
    python scripts/run_main.py --run --wandb                   # also show progress and totals on Weights & Biases

A stopped run can be started again: finished files are kept. Per-prompt files contain benchmark text and stay in the work
folder, which git ignores. Only totals go to results/main_run/.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.request

import dashboard
import length_baseline
import score_run

ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE = {"url": "https://github.com/allenai/reward-bench", "commit": "891b11dd9a77412df8fca276c2f0e9ce3ac355e4"}
PUBLISHED = {"repo": "allenai/reward-bench-2-results", "revision": "b19c7033e964187d12e74a43a07f2d727a3d37e5"}

# Size = the weight files on the model page (28 December 2026). Licences are listed in docs/PLAN.md.
REWARD_MODELS = {
    "qwen3-0.6b": ("Skywork/Skywork-Reward-V2-Qwen3-0.6B", "8c14a4e9e6321deaf572544339b16b8d6bbe8886", 1.2, 32),
    "qwen3-1.7b": ("Skywork/Skywork-Reward-V2-Qwen3-1.7B", "e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc", 3.4, 16),
    "grm-2b": ("Ray2333/GRM-gemma2-2B-rewardmodel-ft", "6a6e503f3c03a88e92c34c4e6860045eb88ec6e9", 5.2, 16),
    "qwen3-4b": ("Skywork/Skywork-Reward-V2-Qwen3-4B", "fd958fef475f323f4e6b195930e3dd918485c668", 8.0, 8),
    "qwen3-8b": ("Skywork/Skywork-Reward-V2-Qwen3-8B", "6f19fdefb933293d4898bdb59a96f7223d998659", 15.1, 4),
}
JUDGES = {
    "phi-3.5-mini": ("microsoft/Phi-3.5-mini-instruct", "2fe192450127e6a83f7441aef6e3ca586c338b77", 7.6),
    "qwen2.5-7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28", 15.2),
}
JUDGE_SEEDS = (0, 1, 2, 3)   # each seed puts the correct answer in a new random place
STAGES = ("published", "rm_v2", "rm_v1", "judge")
MIN_FREE_GPU_GB = 18
MIN_DRIVER = 580             # the pinned package installs torch for CUDA 13.0


class Runner:
    def __init__(self, work, dry):
        self.work, self.dry, self.failed, self.progress = work, dry, [], None
        self.official = work / "reward-bench"
        self.python = self.official / ".venv" / "bin" / "python"

    def call(self, command, cwd=None, env=None):
        command = [str(c) for c in command]
        print("  $", " ".join(command), flush=True)
        if not self.dry:
            subprocess.run(command, cwd=cwd, check=True, env={**os.environ, **(env or {})})

    def step(self, target, action):
        """Do one step unless its file exists. A failed model does not stop the others."""
        if target.exists():
            print(f"  done before: {target.name}")
            return
        started = time.time()
        try:
            action(target)
            if not self.dry:
                print(f"  finished {target.name} in {(time.time() - started) / 60:.1f} min")
                self.tell(target, started, True)
        except (subprocess.CalledProcessError, OSError) as error:
            print(f"  FAILED {target.name}: {error}", file=sys.stderr)
            self.failed.append(target.name)
            self.tell(target, started, False)

    def tell(self, target, started, ok):
        if self.progress:
            self.progress.add(f"{target.parent.name}/{target.stem}", (time.time() - started) / 60, ok)

    def keep(self, made, target):
        """Move one per-prompt file out of the official folder, so that the next run cannot overwrite it."""
        print(f"  keep {made.name} as {target.relative_to(self.work)}")
        if not self.dry:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(made, target)


def install(r, with_judge):
    print(f"\n== Official package, commit {CODE['commit'][:10]}")
    if not (r.official / ".git").exists():
        r.call(["git", "init", "-q", r.official])
        r.call(["git", "-C", r.official, "fetch", "-q", "--depth", "1", CODE["url"], CODE["commit"]])
        r.call(["git", "-C", r.official, "checkout", "-q", "FETCH_HEAD"])
    r.call(["uv", "sync", "--frozen", "--project", r.official, *(["--extra", "vllm"] if with_judge else [])],
           env={"UV_PROJECT_ENVIRONMENT": str(r.official / ".venv")})


def prepare_data(r, with_judge):
    """The exact data files, checked by SHA-256. A copy without the slow Ties subset is made for the judges."""
    print("\n== Data")
    judge_file = r.work / "data" / "judge" / "test.parquet"
    if r.dry:
        print("  get both public files (about 15 MB) and check their SHA-256")
        return judge_file.parent
    for version in (1, 2):
        length_baseline.get_file(version, download=True)
    if with_judge and not judge_file.exists():
        import pyarrow as pa
        import pyarrow.parquet as pq
        table = pq.read_table(length_baseline.local_file(2))
        # the official script needs at least one Ties question (ref + tied) or it stops; the study does not use it
        ties = [i for s, i in zip(table["subset"].to_pylist(), table["id"].to_pylist()) if s == "Ties"]
        number = next(i.split(":")[1] for i in ties)
        keep = [s != "Ties" or i in (f"ref:{number}", f"tied:{number}")
                for s, i in zip(table["subset"].to_pylist(), table["id"].to_pylist())]
        judge_file.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.filter(pa.array(keep)), judge_file)
    return judge_file.parent


def hub_revision(kind, name):
    with urllib.request.urlopen(f"https://huggingface.co/api/{kind}/{name}", timeout=60) as reply:
        return json.load(reply)["sha"]


def check_revisions(stages, judges):
    """Two official commands cannot pin a version. So we stop if the version online is not the planned one."""
    planned = []
    if "rm_v1" in stages:
        planned.append(("datasets", length_baseline.FILES[1]["repo"], length_baseline.FILES[1]["revision"]))
    if "judge" in stages:
        planned += [("models", *JUDGES[j][:2]) for j in judges]
    for kind, name, revision in planned:
        if hub_revision(kind, name) != revision:
            raise SystemExit(f"{name} changed online since the plan was written. Check what changed, then update the revision.")


def check_gpu(r):
    query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    driver = subprocess.run(query, capture_output=True, text=True, check=True).stdout.split()[0]
    if int(driver.split(".")[0]) < MIN_DRIVER:
        raise SystemExit(f"NVIDIA driver {driver} is too old: the pinned package needs {MIN_DRIVER} or newer.")
    code = "import torch; print(torch.cuda.mem_get_info()[0] / 1e9)"
    free = float(subprocess.run([r.python, "-c", code], capture_output=True, text=True, check=True).stdout)
    if free < MIN_FREE_GPU_GB:
        raise SystemExit(f"Only {free:.0f} GB GPU memory is free; {MIN_FREE_GPU_GB} GB are needed.")


def published(r, scores_dir, names):
    print("\n== Stage published: per-prompt scores that others have published (no GPU)")
    base = f"https://huggingface.co/datasets/{PUBLISHED['repo']}/resolve/{PUBLISHED['revision']}"
    for name in names:
        model = REWARD_MODELS[name][0]
        for folder, suffix in (("eval-set-scores", ".json"), ("eval-set", ".official.json")):
            def get(target, url=f"{base}/{folder}/{model}.json"):
                print("  get", url)
                if not r.dry:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    urllib.request.urlretrieve(url, target)
            r.step(scores_dir / "published" / (name + suffix), get)


def rm_v2(r, scores_dir, models, data, extra=(), env=None):
    print("\n== Stage rm_v2: reward models on RewardBench 2")
    for name, (model, revision, _, batch) in models.items():
        def score(target):
            r.call([r.python, "scripts/run_v2.py", "--model", model, *(["--revision", revision] if revision else []),
                    "--dataset", data, "--torch_dtype", "bfloat16", "--attn_implementation", "sdpa",
                    "--max_length", 4096, "--batch_size", batch, "--do_not_save", "--disable_beaker_save", *extra],
                   cwd=r.official, env=env)
            saved = f"{model}-{revision}.json" if revision else f"{model}.json"
            r.keep(r.official / "results/eval-set-scores" / saved, target)
        r.step(scores_dir / "rm_v2" / f"{name}.json", score)


def rm_v1(r, scores_dir, models, extra=(), env=None):
    print("\n== Stage rm_v1: the same models on RewardBench v1")
    for name, (model, revision, _, batch) in models.items():
        def score(target):
            r.call([r.python.parent / "rewardbench", "--model", model, *(["--revision", revision] if revision else []),
                    "--not_quantized", "--torch_dtype", "bfloat16", "--attn_implementation", "sdpa", "--batch_size", batch, *extra],
                   cwd=r.official, env=env)
            r.keep(r.official / "results" / f"{model}_outputs.jsonl", target)
        r.step(scores_dir / "rm_v1" / f"{name}.jsonl", score)


def judge(r, scores_dir, names, data):
    print("\n== Stage judge: LLM judges, four answers in one prompt, the correct one in a new random place for each seed")
    for name in names:
        model = JUDGES[name][0]
        for seed in JUDGE_SEEDS:
            def score(target):
                r.call([r.python, "scripts/run_generative_v2.py", "--model", model, "--force_local", "--dataset", data,
                        "--seed", seed, "--vllm_max_seq_length", 12288, "--do_not_save", "--disable_beaker_save"], cwd=r.official)
                r.keep(r.official / "results/eval-set-scores" / f"{model}.json", target)
            r.step(scores_dir / "judge" / f"{name}-seed{seed}.json", score)


def smoke(work):
    """Everything except the GPU, the judges and the real models. Nothing is written to results/."""
    r = Runner(work, dry=False)
    install(r, with_judge=False)
    prepare_data(r, with_judge=False)
    scores_dir, tiny = work / "smoke" / "scores", work / "smoke" / "tiny-model"
    shutil.rmtree(work / "smoke", ignore_errors=True)
    # the official script builds file names from the model name, so the tiny model gets a short relative one
    link = r.official / "tiny-model"
    r.call([r.python, ROOT / "scripts/make_tiny_model.py", tiny])
    link.unlink(missing_ok=True)
    link.symlink_to(tiny)
    models = {"tiny-random": ("tiny-model", None, 0, 4)}
    env = {"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT / "scripts/cpu_only")}   # the official code expects a GPU
    rm_v2(r, scores_dir, models, length_baseline.local_file(2).parent, extra=["--debug"], env=env)
    rm_v1(r, scores_dir, models, extra=["--debug"], env=env)
    if r.failed:
        raise SystemExit("smoke test failed")
    data = score_run.report(scores_dir, work / "smoke" / "report", real=False)
    print("\nSmoke test passed. Prompts scored:", {k: v["tiny-random"]["prompts"] for k, v in data["stages"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="really do it; without this flag nothing happens")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--only", nargs="+", choices=[*REWARD_MODELS, *JUDGES], help="only these models")
    parser.add_argument("--work", type=pathlib.Path, default=ROOT / "work", help="folder for code, data and per-prompt files")
    parser.add_argument("--wandb", action="store_true", help="numbers only; needs wandb and a login")
    args = parser.parse_args()
    work = args.work.resolve()
    length_baseline.DATA = work / "data"
    if args.smoke:
        return smoke(work)

    chosen = args.only or [*REWARD_MODELS, *JUDGES]
    models = {k: v for k, v in REWARD_MODELS.items() if k in chosen}
    judges = [j for j in JUDGES if j in chosen] if "judge" in args.stages else []
    needs_gpu = bool(judges or (models and {"rm_v1", "rm_v2"} & set(args.stages)))
    r = Runner(work, dry=not args.run)
    if r.dry:
        size = sum(m[2] for m in models.values()) * needs_gpu + sum(JUDGES[j][2] for j in judges)
        print(f"DRY RUN: nothing is downloaded, scored or written. Model files needed: about {size:.0f} GB.\nWork folder: {work}")
    elif shutil.which("uv") is None:
        raise SystemExit("uv is missing: https://docs.astral.sh/uv/")
    if needs_gpu:
        install(r, bool(judges))
    judge_data = prepare_data(r, bool(judges))
    if not r.dry:
        check_revisions(args.stages, judges)
        if needs_gpu:
            check_gpu(r)
        if args.wandb:
            r.progress = dashboard.Progress(dashboard.start("progress", "progress", {"stages": list(args.stages), "models": list(chosen)}))
    scores_dir = work / "scores"
    if "published" in args.stages:
        published(r, scores_dir, models)
    if "rm_v2" in args.stages and models:
        rm_v2(r, scores_dir, models, length_baseline.local_file(2).parent)
    if "rm_v1" in args.stages and models:
        rm_v1(r, scores_dir, models)
    if judges:
        judge(r, scores_dir, judges, judge_data)
    print("\n== Report: totals only, in results/main_run/")
    if r.dry:
        print("\nTo start: python scripts/run_main.py --run")
        return
    if r.progress:
        r.progress.run.finish()
    data = score_run.report(scores_dir, ROOT / "results" / "main_run")
    if args.wandb:
        dashboard.send_totals(data)
    if r.failed:
        raise SystemExit(f"These steps failed: {r.failed}. Start the same command again to retry only them.")


if __name__ == "__main__":
    main()
