"""Does the frozen test give the same scores after a code change as before?

Run `save` once with each version of the code, then compare the two files:

    PYTHONPATH=<old code>/src python -B test_clips.py save --out before.npz
    PYTHONPATH=<new code>/src python -B test_clips.py save --out after.npz
    python -B test_clips.py compare before.npz after.npz

Expected: every clip that fits the model's window or has a stored moment keeps
its scores exactly. Only longer clips without a stored moment may differ.
Nothing in the project or the model folder is changed.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np


def save(args) -> None:
    import sed
    import soundfile as sf
    from sed.config import Config, ProjectLayout
    from sed.data.training_window import read_sidecar, recorded_onset_s
    from sed.train.eval import _collect_predictions, _load_model_classes, _model_config

    layout = ProjectLayout(args.project)
    model = layout.model_dir(args.model)
    cfg = _model_config(model, Config())
    source = args.test_csv or layout.dataset_dir / "test.csv"
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "test.csv").write_bytes(source.read_bytes())
        probs, targets, classes, rows = _collect_predictions(
            cfg, args.project, next(model.glob("*.ckpt")), Path(folder), _load_model_classes(model))
    paths = [r["path"] for r in rows]
    long = [sf.info(p).duration > cfg.features.window_seconds + 1e-6 for p in paths]
    marked = [recorded_onset_s(read_sidecar(p)) is not None for p in paths]
    np.savez(args.out, probs=probs, targets=targets, classes=classes, paths=paths,
             long=long, marked=marked, code=str(Path(sed.__file__).parent))
    print(f"{len(paths)} clips, {sum(long)} longer than the window, "
          f"{sum(a and not b for a, b in zip(long, marked))} of them without a stored moment")


def compare(args) -> None:
    a, b = np.load(args.before), np.load(args.after)
    if str(a["code"]) == str(b["code"]):
        raise SystemExit("both files come from the same code")
    if list(a["paths"]) != list(b["paths"]) or list(a["classes"]) != list(b["classes"]):
        raise SystemExit("the two files hold different clips or classes")
    may_differ = b["long"] & ~b["marked"]
    change = np.abs(a["probs"] - b["probs"]).max(axis=1)
    moved = change > 1e-5
    print(f"clips that must stay the same: {(~may_differ).sum()}, changed: {(moved & ~may_differ).sum()}")
    print(f"long clips without a stored moment: {may_differ.sum()}, changed: {(moved & may_differ).sum()}")
    for name, z in (("before", a), ("after", b)):
        right = z["probs"].argmax(axis=1) == z["targets"].argmax(axis=1)
        print(f"{name}: strongest class right in {right.sum()} of {len(right)}"
              + (f", in {right[may_differ].sum()} of the {may_differ.sum()} that may differ" if may_differ.any() else ""))
    print("pass" if not (moved & ~may_differ).any() else "FAIL: a clip changed that should not have")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("save")
    p.add_argument("--project", default="cheers")
    p.add_argument("--model", required=True)
    p.add_argument("--test-csv", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=save)
    p = sub.add_parser("compare")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.set_defaults(run=compare)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
