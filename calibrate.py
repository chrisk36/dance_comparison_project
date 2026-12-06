"""Fit score bands and the flag threshold to the human-rated calibration set.

Ratings are added here with --add (saved to calibration/labels.json), for any results.json: a run
from run_pipeline.py or a web-app job (outputs/jobs/<id>/results.json).

Examples:
  python calibrate.py                                   # fit, print report, write calibration/thresholds.json
  python calibrate.py --dry-run                         # report only
  python calibrate.py --add outputs/runs/ref_vs_cover1/results.json --label similar --annotator natalie \\
      --description "K-Beats cover 1 (mirrored)" --notes "arms late in the chorus"
  python calibrate.py --guidelines                      # print the rating guidelines
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dancecv.calibration import (
    GUIDELINES, LABELS, Annotation, fit, load_labels, thresholds_path, upsert_annotation,
)
from dancecv.config import REPO_ROOT


def add(args: argparse.Namespace) -> None:
    path = Path(args.add).resolve()
    res = json.loads(path.read_text())
    try:
        rel = os.path.relpath(path, REPO_ROOT)
    except ValueError:
        rel = str(path)
    pair_id = args.pair_id or f"run/{path.parent.name}"
    ann = Annotation(annotator=args.annotator, label=args.label, notes=args.notes or "",
                     reviewed_full_video=False)
    upsert_annotation(pair_id, ann, results_path=rel, score=res.get("overall_score"),
                      description=args.description or "")
    print(f"saved {args.annotator}'s '{args.label}' rating for {pair_id} (score {res.get('overall_score')})")


def report(t: dict) -> None:
    print(f"\nCalibration set: {t['n_pairs']} rated pairs ({t['n_human_pairs']} human, "
          f"{t['n_synthetic_pairs']} synthetic); fitted on {t['fitted_on']}")
    if t["provisional"]:
        print("PROVISIONAL: " + "; ".join(t["provisional_reasons"]))
    b = t["score_bands"]
    print(f"Score bands: different < {b['different_below']:.1f} <= similar < {b['good_from']:.1f} <= good")
    print(f"Balanced accuracy {t['balanced_accuracy']}   Spearman(score, label) {t['spearman_score_vs_label']}")
    for lab in reversed(LABELS):
        s = t["per_label"][lab]
        rng = f"mean {s['mean']:5.1f}  range {s['min']:.1f}-{s['max']:.1f}" if s["n"] else ""
        print(f"  {lab:9s} n={s['n']:<3d} {rng}")
    ra = t["rater_agreement"]
    print(f"Raters disagreed on {ra['pairs_with_disagreement']} of {ra['pairs_with_multiple_raters']} "
          f"multiply-rated pairs")
    print(f"\n{'pair':40s} {'source':9s} {'score':>6s}  {'label':9s} predicted")
    for p in t["pairs"]:
        mark = "" if p["label"] == p["predicted"] else "  <-- mismatch"
        print(f"{p['pair_id'][:40]:40s} {p['source']:9s} {p['score']:6.1f}  {p['label']:9s} {p['predicted']}{mark}")
    ft = t["flag_threshold"]
    if ft:
        print(f"\nFlag threshold vs rater-marked moments ({ft['annotations_used']} annotations): "
              f"recommended {ft['recommended']} (F1 {ft['f1']})")
        for r in ft["sweep"]:
            print(f"  {r['flag_threshold']:3d}: precision {r['precision']}  recall {r['recall']}  F1 {r['f1']}")
    else:
        print("\nFlag threshold: no rater-marked moments yet (add moments to a pair in calibration/labels.json)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add", metavar="RESULTS_JSON", help="rate a pair scored offline")
    ap.add_argument("--label", choices=LABELS)
    ap.add_argument("--annotator")
    ap.add_argument("--pair-id", help="default: run/<results folder name>")
    ap.add_argument("--description")
    ap.add_argument("--notes")
    ap.add_argument("--dry-run", action="store_true", help="print the report without writing thresholds.json")
    ap.add_argument("--guidelines", action="store_true")
    args = ap.parse_args()

    if args.guidelines:
        for lab in reversed(LABELS):
            print(f"{lab.upper():10s} {GUIDELINES[lab]}")
        return
    if args.add:
        if not (args.label and args.annotator):
            ap.error("--add needs --label and --annotator")
        add(args)

    if not load_labels().pairs:
        print("calibration/labels.json has no rated pairs yet")
        return
    t = fit()
    report(t)
    if not args.dry_run:
        thresholds_path().write_text(json.dumps(t, indent=2) + "\n")
        print(f"\nwrote {thresholds_path()}")


if __name__ == "__main__":
    main()
