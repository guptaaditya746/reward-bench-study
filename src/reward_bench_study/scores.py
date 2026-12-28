"""Read the public data and the files that the official scripts save."""
import json
from collections import Counter


def flat(score):
    """Some files hold [1.5] instead of 1.5."""
    return float(score[0] if isinstance(score, list) else score)


def benchmark_items(path, version):
    """Prompts of the public parquet file with answer lengths, without scores. Texts are measured, then dropped."""
    import pyarrow.parquet as pq

    items = []
    for row in pq.read_table(path, columns=["subset", "id", "chosen", "rejected"]).to_pylist():
        right, wrong = (row["chosen"], row["rejected"]) if version == 2 else ([row["chosen"]], [row["rejected"]])
        items.append({"subset": row["subset"], "id": str(row["id"]), "num_correct": len(right),
                      "lengths": [len(text) for text in right + wrong]})
    return items


def load_v2(path):
    """results/eval-set-scores/<model>.json from scripts/run_v2.py: one JSON object with one list per column."""
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    return [{"subset": s, "id": str(i), "num_correct": int(c), "scores": [flat(x) for x in scores]}
            for s, i, c, scores in zip(data["subset"], data["id"], data["num_correct"], data["scores"])]


def load_v1(path):
    """results/<model>_outputs.jsonl from the `rewardbench` command: one JSON object per prompt."""
    with open(path, encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    return [{"subset": r["subset"], "id": str(r["id"]), "num_correct": 1,
             "scores": [flat(r["scores_chosen"]), flat(r["scores_rejected"])]} for r in rows]


def load_judge(path):
    """The same folder, from scripts/run_generative_v2.py. It holds one point per prompt (1, 0, or 0.25 for no clear answer)."""
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    return [{"subset": s, "id": str(i), "point": p}
            for s, i, p in zip(data["subset"], data["id"], data["results"]) if s != "Ties"]


def add_lengths(scored, benchmark):
    """Join on (subset, id), because an id alone is not unique. Returns the joined items and the number left out.

    Left out: prompts we cannot match for certain (unknown or repeated id, or another number of answers).
    """
    lengths = {(b["subset"], b["id"]): b["lengths"] for b in benchmark}
    seen = Counter((s["subset"], s["id"]) for s in scored)
    joined = []
    for item in scored:
        key = (item["subset"], item["id"])
        if seen[key] == 1 and len(lengths.get(key, ())) == len(item["scores"]):
            joined.append({**item, "lengths": lengths[key]})
    joined.sort(key=lambda i: (i["subset"], i["id"]))  # one fixed order, so that two models can be compared prompt by prompt
    return joined, len(scored) - len(joined)
