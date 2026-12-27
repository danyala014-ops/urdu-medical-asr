"""Compare prescription extraction methods on test consultations (eval_sets/rx_cases*.json).

    python -m medquill.evaluation.benchmark_rx rules                                   # keyword rules (medquill/prescription/rules.py)
    python -m medquill.evaluation.benchmark_rx models/llm/Qwen3.5-2B-Q4_K_M.gguf ...    # one or more local LLMs
    python -m medquill.evaluation.benchmark_rx --cases eval_sets/rx_cases_heldout.json rules  # another test set
    python -m medquill.evaluation.benchmark_rx hybrid:models/llm/Qwen3.5-2B-Q4_K_M.gguf   # rules + LLM (llm_extract.combine)
    python -m medquill.evaluation.benchmark_rx labels:models/llm/Qwen3.5-4B-IQ4_XS.gguf   # rules + LLM sentence labels
    python -m medquill.evaluation.benchmark_rx labels-veto:...                            # ...and drop rule items labelled "question"

Per method: recall / precision / F1 over all expected items, per section; key details (e.g. the
corrected dose "Risek 40 mg") and forbidden items (a medicine the doctor said not to take);
seconds per consultation and memory. Results go to results/rx__<method>.json.
"""

import json
import sys
import time
from pathlib import Path

import medquill.prescription.llm as llm_extract
import medquill.prescription.rules as prescription
from medquill.paths import EVAL_SETS, RESULTS

SECTIONS = ["complaints", "findings", "diagnoses", "medicines", "tests", "instructions", "followup", "suggestions"]


def load_cases(files=None):
    cases = []
    for p in files or [EVAL_SETS / "rx_cases.json", EVAL_SETS / "rx_cases_private.json"]:
        if Path(p).exists():
            cases += json.loads(Path(p).read_text(encoding="utf-8"))["cases"]
    return cases


def predicted(out):
    """Extraction output -> {section: [lower-case item text]} in the benchmark's sections."""
    text = lambda items: [f"{i['name']} {i.get('detail', '')}".lower() for i in items]
    return {
        "complaints": text(out["complaints"]),
        "findings": text(out["findings"]),
        "diagnoses": text(out["diagnoses"]),
        "medicines": text(out["medicines"]),
        "tests": text(out["tests"]),
        "instructions": text(out["diet"] + out["lifestyle"] + out.get("advice", [])),
        "followup": text(out["followup"]),
        "suggestions": text(out["suggestions"]),
    }


def hit(item_text, keywords):
    return any(k.lower() in item_text for k in keywords)


def score(case, out):
    pred = predicted(out)
    res = {}
    for sec in SECTIONS:
        exp = case["expect"].get(sec, [])
        got = pred[sec]
        tp = sum(any(hit(g, kw) for g in got) for kw in exp)
        fp = sum(not any(hit(g, kw) for kw in exp) for g in got)
        res[sec] = {"tp": tp, "fn": len(exp) - tp, "fp": fp}
    details = [any(hit(g, [item]) and hit(g, d if isinstance(d, list) else [d]) for g in pred[sec])
               for sec, item, d in case.get("details", [])]
    forbidden = [any(hit(g, [kw]) for g in pred[sec]) for sec, kw in case.get("forbidden", [])]
    return res, details, forbidden


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def run(method, cases, tag=""):
    llm = None
    kind, _, model = method.partition(":") if ":" in method else ("", "", method)
    hybrid = kind == "hybrid"
    sentences_done = 0
    if method != "rules":
        t0 = time.time()
        llm = llm_extract.LocalLLM(model)
        print(f"  model loaded in {time.time() - t0:.1f} s", flush=True)
    totals = {s: {"tp": 0, "fp": 0, "fn": 0} for s in SECTIONS}
    details, forbidden, times, per_case, mem = [], [], [], [], 0
    try:
        for case in cases:
            t0 = time.time()
            try:
                if llm is None:
                    out = prescription.extract(case["lines"])
                elif kind in ("labels", "labels-veto"):
                    sents = prescription.doctor_sentences(case["lines"])
                    labels = llm_extract.label_sentences(sents, llm)
                    sentences_done += len(sents)
                    out = llm_extract.add_labelled(prescription.extract(case["lines"]), list(zip(sents, labels)),
                                                   veto=kind == "labels-veto")
                elif hybrid:
                    out = llm_extract.combine(prescription.extract(case["lines"]), llm_extract.extract(case["lines"], llm))
                else:
                    out = llm_extract.extract(case["lines"], llm)
                error = None
            except Exception as e:  # count as an empty answer, keep going
                out, error = prescription.extract([]), repr(e)
            dt = time.time() - t0
            times.append(dt)
            if llm:
                mem = max(mem, llm.memory_mb() or 0)
            res, d, f = score(case, out)
            for s in SECTIONS:
                for k in totals[s]:
                    totals[s][k] += res[s][k]
            details += d
            forbidden += f
            per_case.append({"id": case["id"], "seconds": round(dt, 1), "error": error, "score": res, "output": out,
                             "tokens": getattr(llm, "last_usage", None)})
            sec_f1 = prf(sum(r["tp"] for r in res.values()), sum(r["fp"] for r in res.values()), sum(r["fn"] for r in res.values()))[2]
            print(f"  {case['id']:<26} {dt:6.1f} s  F1 {sec_f1:.2f}{'  ERROR ' + error if error else ''}", flush=True)
    finally:
        if llm:
            llm.close()
    tp, fp, fn = (sum(t[k] for t in totals.values()) for k in ("tp", "fp", "fn"))
    p, r, f1 = prf(tp, fp, fn)
    summary = {
        "method": (f"{kind}-" if kind else "") + Path(model).stem,
        "seconds_per_sentence": round(sum(times) / sentences_done, 1) if sentences_done else None,
        "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
        "per_section_f1": {s: round(prf(**totals[s])[2], 2) for s in SECTIONS},
        "details_right": f"{sum(details)}/{len(details)}",
        "forbidden_hits": f"{sum(forbidden)}/{len(forbidden)}",
        "seconds_avg": round(sum(times) / len(times), 1), "seconds_max": round(max(times), 1),
        "memory_mb": mem or None,
        "file_mb": round(Path(model).stat().st_size / 1e6) if method != "rules" else 0,
    }
    out_path = RESULTS / f"rx{tag}__{summary['method']}.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "cases": per_case}, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def main():
    args = sys.argv[1:]
    files, tag = None, ""
    if "--cases" in args:
        i = args.index("--cases")
        files, tag = [args[i + 1]], "_" + Path(args[i + 1]).stem.replace("rx_cases_", "")
        args = args[:i] + args[i + 2:]
    cases = load_cases(files)
    print(f"{len(cases)} consultations")
    rows = []
    for method in args or ["rules"]:
        print(f"== {method}", flush=True)
        rows.append(run(method, cases, tag))
        print(json.dumps(rows[-1], indent=1), flush=True)
    print("\nmethod                      F1    P     R     details forbidden  s/consult  RAM MB  file MB")
    for s in rows:
        print(f"{s['method']:<26} {s['f1']:.2f}  {s['precision']:.2f}  {s['recall']:.2f}  {s['details_right']:>7} "
              f"{s['forbidden_hits']:>9}  {s['seconds_avg']:>9}  {s['memory_mb'] or '-':>6}  {s['file_mb']:>7}")


if __name__ == "__main__":
    main()
