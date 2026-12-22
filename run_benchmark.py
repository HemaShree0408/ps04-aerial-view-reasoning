"""Answer a whole question file and write answers.jsonl in the official format.

    python run_benchmark.py                                   # practice set, full pipeline, scored
    python run_benchmark.py --data path/to/test --out outputs/answers.jsonl
    python run_benchmark.py --use-labels                      # true labels instead of models (tests reasoning)
    python run_benchmark.py --scenes-only                     # just run the vision models and cache scenes
    python run_benchmark.py --no-vlm                          # template parser only, no API calls

The data folder needs questions.jsonl (id, pair_id, pre_image, post_image, question) with image paths
relative to it. If it also has answers.jsonl, the result is scored.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from backend import config, geometry, pipeline, scene as scene_mod


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def correct(got, key):
    if isinstance(key, int) and not isinstance(key, bool):
        if not isinstance(got, int):
            return False
        return got == key if key <= 20 else abs(got - key) <= 0.1 * key
    return str(got).lower() == str(key).lower()


def score(answers, keys):
    by_id = {a["id"]: a for a in answers}
    per_type, ious, cbd = defaultdict(list), [], []
    for k in keys:
        a = by_id.get(k["id"])
        ok = a is not None and correct(a["answer"], k["answer"])
        per_type[k.get("type", "?")].append(ok)
        if str(k["answer"]) == config.CBD or (a and a["answer"] == config.CBD):
            cbd.append(ok)
        ious.append(geometry.box_iou(a["region"] if a else None, k["region"]))
    print("\n=== score ===")
    for t in sorted(per_type):
        v = per_type[t]
        print(f"type {t}: {sum(v)}/{len(v)} correct")
    allv = [x for v in per_type.values() for x in v]
    print(f"answers: {sum(allv)}/{len(allv)} ({100 * sum(allv) / max(len(allv), 1):.1f}%)")
    print(f"region IoU: mean {sum(ious) / max(len(ious), 1):.3f}, >=0.5 on {sum(i >= .5 for i in ious)}/{len(ious)}")
    print(f"'cannot be determined' cases right: {sum(cbd)}/{len(cbd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA / "practice"))
    ap.add_argument("--out", default=str(config.OUTPUTS / "answers.jsonl"))
    ap.add_argument("--use-labels", action="store_true")
    ap.add_argument("--scenes-only", action="store_true")
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--guardrail", default="off", help="off (default for benchmark) | warn | strict")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    data = Path(args.data)
    qs = load_jsonl(data / "questions.jsonl")
    pairs = {}
    for q in qs:
        pairs.setdefault(q["pair_id"], (data / q["pre_image"], data / q["post_image"]))
    print(f"{len(qs)} questions on {len(pairs)} image pairs")

    scenes, t0 = {}, time.time()
    for i, (pid, (pre, post)) in enumerate(pairs.items(), 1):
        if args.use_labels:
            scenes[pid] = scene_mod.from_labels(data / "labels" / f"{pid}.json", pid)
            continue
        if args.guardrail != "off":
            g = pipeline.guard(pre, post, args.guardrail)
            if not g["allowed"]:
                print(f"  {pid}: guardrail {g['status']} -> its questions get 'cannot be determined'")
                scenes[pid] = None
                continue
        try:
            scenes[pid] = pipeline.get_scene(pre, post, pid, use_cache=not args.no_cache)
        except Exception as e:      # a processing error, flagged, never silently turned into an answer
            print(f"  {pid}: PROCESSING ERROR {e}", file=sys.stderr)
            scenes[pid] = None
        s = scenes[pid]
        print(f"  [{i}/{len(pairs)}] {pid}: {s['counts']['total'] if s else '-'} buildings  ({time.time() - t0:.0f}s)", flush=True)
    if args.scenes_only:
        return

    answers, failed = [], 0
    for q in qs:
        s = scenes[q["pair_id"]]
        if s is None:
            failed += 1
            answers.append({"id": q["id"], "answer": config.CBD, "region": None})
            continue
        r = pipeline.ask(s, q["question"], q["id"], use_vlm=not args.no_vlm)
        answers.append(pipeline.official(r, q["id"]))
        if r["parser"] != "template":
            print(f"  {q['id']} [{r['parser']}] {q['question'][:70]!r} -> {r['question_type']}: {r['answer']}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(a) + "\n" for a in answers), encoding="utf-8")
    print(f"wrote {len(answers)} answers to {out}" + (f"  ({failed} from failed pairs)" if failed else ""))
    if (data / "answers.jsonl").exists():
        score(answers, load_jsonl(data / "answers.jsonl"))


if __name__ == "__main__":
    main()
