"""Progress and totals on Weights & Biases. Numbers only: never a prompt, an answer or a per-prompt score.

Switched on with `--wandb` in scripts/run_main.py. Needs: pip install wandb, and a login (`wandb login` or WANDB_API_KEY).
"""
PROJECT = "reward-bench-study"


def start(name, group, config):
    """A W&B run that sends no code, console text, host name or machine details."""
    import wandb

    quiet = wandb.Settings(console="off", save_code=False, disable_git=True, x_disable_meta=True, x_disable_stats=True, host="private")
    return wandb.init(project=PROJECT, name=name, group=group, config=config, settings=quiet)


class Progress:
    """One point per finished step, so a long run can be watched from a phone."""

    def __init__(self, run):
        self.run, self.finished, self.failed = run, 0, 0

    def add(self, step, minutes, ok):
        self.finished += ok
        self.failed += not ok
        self.run.log({"steps_finished": self.finished, "steps_failed": self.failed, "minutes": minutes, f"minutes/{step}": minutes})


def totals(data):
    """(name, stage, numbers) for every model and judge in the report."""
    for stage, rows in data["stages"].items():
        for name, row in rows.items():
            if stage == "judge":
                out = {"accuracy": row["accuracy"], "first_place_effect": row["first_place_effect"]["value"], "verdict": row["verdict"]}
            else:
                out = {"official": row["official"]["value"], "calibration_error": row["calibration"]["error"],
                       **{f"subset/{k}": v for k, v in row["subsets"].items()}}
                if "length" in row:
                    low, high = row["length"]["gap"]["corrected_interval"]
                    out |= {"length_gap": row["length"]["gap"]["value"], "length_gap_low": low, "length_gap_high": high,
                            "verdict": row["length"].get("verdict", row["length"]["gap_verdict"])}
            yield f"{stage}: {name}", stage, {"prompts": row["prompts"], **out}


def send_totals(data):
    for name, stage, numbers in totals(data):
        with start(name, stage, {"what": data["what"]}) as run:
            run.summary.update(numbers)
