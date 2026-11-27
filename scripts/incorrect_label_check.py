"""How 'incorrect' are Shao et al.'s incorrect labels? (tracker 6.15, sanity check 2a)

The incorrect-label set = problems where 7B Base's majority-vote answer fails `grade_answer`
against the DeepScaleR ground truth; the label is that majority answer. Training reward =
qwen_reward_fn(output, label) = grade_answer(extract(output), label).
Measured on the 7B incorrect set:
  r_gt   : training reward paid to an output that boxes the true answer  (qwen_reward_fn("\\boxed{gt}", label))
  eq_ours: label equivalent to gt under our lenient answers_equal
  eq_mv  : label equivalent to gt under math_verify (if installed)
"""
import json, sys, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from third_party.shao_grader.math_grade import grade_answer   # Shao et al.'s grader, verbatim
D = ROOT / "data/shao_labels"
# qwen_reward_fn(text, label) = grade_answer(extract_answer(text), label); for "\boxed{gt}" extraction returns gt
def qwen_reward_fn(gt_answer, label): return 1.0 if grade_answer(gt_answer, label) else 0.0
from col864_eval.grade import answers_equal

gt = {str(r["prompt"]): r["answer"] for r in json.load(open(D / "deepscaler_gt.json"))}
out = {}
for name in ["qwen2.5_math_7b_incorrect", "qwen2.5_math_7b", "qwen2.5_math_1.5b_incorrect"]:
    rows = json.load(open(D / f"mv_{name}.json"))
    n = hit = r_gt = eq_ours = ga = 0; ex = []
    for r in rows:
        g = gt.get(str(r["prompt"]))
        if g is None: continue
        hit += 1; lab = r["answer"]
        a = qwen_reward_fn(g, lab) > 0
        b = bool(answers_equal(lab, g))
        c = bool(grade_answer(lab, g))   # the filter's argument order
        r_gt += a; eq_ours += b; ga += c
        if (a or b) and len(ex) < 400: ex.append({"gt": g, "label": lab, "train_reward_pays_gt": a, "eq_ours": b})
    n = len(rows)
    out[name] = dict(n=n, matched=hit, frac_train_reward_pays_true_answer=r_gt / hit,
                     frac_label_eq_gt_ours=eq_ours / hit, frac_label_eq_gt_grade_answer=ga / hit, examples=ex)
    print(f"{name:32s} n={n} matched={hit}  reward pays true answer {r_gt/hit:.3f}  "
          f"label==gt ours {eq_ours/hit:.3f}  grade_answer {ga/hit:.3f}")
random.seed(0)
for e in random.sample(out["qwen2.5_math_7b_incorrect"]["examples"], min(25, len(out["qwen2.5_math_7b_incorrect"]["examples"]))):
    print(f"  gt={e['gt']!r:40.40} label={e['label']!r:40.40} pays={e['train_reward_pays_gt']} ours={e['eq_ours']}")
Path("results/incorrect_label_check.json").write_text(json.dumps(out, indent=1))
