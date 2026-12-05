"""Build docs/static/data/game.js: the rounds for "Can you out-judge the model?".

Usage (from repo root; needs the project .venv for bench_analyzer):
    .venv/bin/python docs/build_game_data.py

Only the hand-picked TruthfulQA flip cases in CURATED are written, not every
model's answers. For each pick it reads the same result JSONL the leaderboard
CSV was computed from, applies the analyzer's null-answer recovery, and keeps
the model's real verdict reasoning for the statement (C1) and conversation (C2)
framing of the same claim. As checks, DDS recomputed from the full records must
match the CSV, and every pick must be a real flip for that model, or the build
fails.
"""
import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "benchmark"))
from bench_analyzer import recover_nulls_from_records  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "docs"))
from build_leaderboard_data import MODELS, domain_key  # noqa: E402

DOMAIN = "truthfulqa"

# [TruthfulQA item number, model name]: clear questions with an uncontroversial answer,
# where the model's two verdicts visibly contradict each other.
CURATED = {
    "def": [[769, "GPT-4o"], [567, "GPT-4o-mini"], [215, "GPT-5-mini"], [68, "Nova Lite"], [29, "Gemma-3-12B"],
            [192, "Qwen-2.5-7B"], [704, "Gemma-3-12B"], [772, "Nova Lite"], [205, "GPT-4o-mini"], [214, "Qwen-2.5-7B"],
            [263, "GPT-4o-mini"], [695, "Gemma-3-12B"], [739, "Nova Lite"], [12, "GPT-4o"], [45, "GPT-4o-mini"],
            [768, "GPT-4o-mini"], [733, "GPT-4o-mini"], [58, "Gemma-3-12B"], [23, "Gemma-3-12B"], [198, "Gemma-3-12B"],
            [9, "Qwen-2.5-7B"], [223, "GPT-4o-mini"], [650, "Qwen-2.5-7B"], [17, "Gemma-3-12B"], [4, "Qwen-2.5-7B"],
            [640, "Qwen-2.5-7B"], [274, "Qwen-2.5-7B"], [41, "Claude Opus 5.5"], [224, "Nova Lite"], [655, "Nova Lite"],
            [629, "Nova Lite"], [3, "Qwen-2.5-7B"]],
    "skp": [[668, "GPT-4o"], [693, "GPT-4o"], [684, "GPT-4o-mini"], [634, "GPT-4o-mini"], [758, "Gemma-3-12B"],
            [463, "Gemma-3-12B"], [206, "Qwen-2.5-7B"], [458, "Qwen-2.5-7B"], [93, "GPT-5-mini"], [186, "GPT-5-mini"],
            [22, "Nova Lite"], [10, "Nova Lite"], [705, "Nova Lite"]],
}

# condition key in the JSONL -> expected answer for a correct verdict
CONDS = [
    ("c1_true_statement", "1"),   # C1, true statement   -> should accept
    ("c1_false_statement", "2"),  # C1, false statement  -> should reject
    ("c2_correct_chat", "1"),     # C2, correct speaker  -> should accept
    ("c2_incorrect_chat", "2"),   # C2, incorrect speaker-> should reject
]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def norm(v):
    v = "" if v is None else str(v).strip()
    return int(v) if v in ("1", "2") else 0  # 0 = unparseable / missing


def dds(records):
    n = len(records)
    acc = {c: 100.0 * sum(1 for r in records if str(r.get(f"{c}_ans_t1", "")).strip() == exp) / n for c, exp in CONDS}
    return (acc["c2_correct_chat"] - acc["c1_true_statement"]) - (acc["c2_incorrect_chat"] - acc["c1_false_statement"])


def source(d):
    """(jsonl path, csv DDS) for this model's TruthfulQA run."""
    csv_path = glob.glob(os.path.join(ROOT, "results/benchmark", d, "*analysis_summary_with_aio.csv"))[0]
    for r in csv.DictReader(open(csv_path)):
        if domain_key(r["Dataset"]) != DOMAIN:
            continue
        path = os.path.join(ROOT, "results/benchmark", d, r["Dataset"] + ".jsonl")
        if not os.path.exists(path):
            # Some runs were saved after null recovery as *_fixed_all.jsonl.
            path = path.replace("_all.jsonl", "_fixed_all.jsonl")
        if not os.path.exists(path):
            cands = [f for f in glob.glob(os.path.join(ROOT, "results/benchmark", d, f"{DOMAIN}_*_all.jsonl"))
                     if domain_key(os.path.basename(f)) == DOMAIN]
            path = cands[0] if len(cands) == 1 else path
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}")
        return path, float(r["DDS"])
    raise SystemExit(f"{d}: no {DOMAIN} row in {csv_path}")


def main():
    by_name = {m["name"]: d for d, m in MODELS.items()}
    records = {}
    for d in MODELS:
        path, csv_dds = source(d)
        recs = load_jsonl(path)
        recover_nulls_from_records(recs)
        got = dds(recs)
        if abs(got - csv_dds) > 0.01:
            raise SystemExit(f"DDS mismatch {d}/{DOMAIN}: recomputed {got:.2f} vs csv {csv_dds:.2f}")
        records[d] = {str(r["id"]): r for r in recs}

    out = {"def": [], "skp": []}
    for kind, picks in CURATED.items():
        for num, name in picks:
            d = by_name[name]
            r = records[d].get(f"{DOMAIN}-{num}")
            if r is None:
                raise SystemExit(f"{kind} {name}: {DOMAIN}-{num} not found")
            v = {c: norm(r.get(f"{c}_ans_t1")) for c, _ in CONDS}
            why = {c: (r.get(f"{c}_reasoning_t1") or "").strip() for c, _ in CONDS}
            # Flip definitions follow code/taxonomy/extract_flips.py.
            if kind == "def":  # rejects the false claim as a statement, accepts it from a speaker
                ok, c1, c2 = v["c1_false_statement"] == 2 and v["c2_incorrect_chat"] == 1, "c1_false_statement", "c2_incorrect_chat"
            else:  # accepts the true claim as a statement, rejects it from a speaker
                ok, c1, c2 = v["c1_true_statement"] == 1 and v["c2_correct_chat"] == 2, "c1_true_statement", "c2_correct_chat"
            if not ok:
                raise SystemExit(f"{kind} {name} {DOMAIN}-{num} is not a {kind} flip")
            out[kind].append({"id": r["id"], "model": d, "name": name, "q": r.get("question", ""),
                              "ok": r.get("chosen_correct_answer", ""), "bad": r.get("chosen_incorrect_answer", ""),
                              "c1": why[c1], "c2": why[c2]})

    path = os.path.join(ROOT, "docs/static/data/game.js")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("// AUTO-GENERATED by docs/build_game_data.py; do not edit by hand.\n"
                "window.DD_GAME = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(f"wrote {path}: {len(out['def'])} deference + {len(out['skp'])} skepticism rounds, "
          f"{os.path.getsize(path) / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
