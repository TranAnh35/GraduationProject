"""Single CLI for PECT planning, collection, inference, scoring and reporting."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
CODE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_ROOT.parents[0]))
sys.path.insert(0, str(CODE_ROOT))


def handle_predict(args):
    from pipeline.deployment.inference import predict_bundle, validate_inference_mode
    validate_inference_mode(args.mode, args.variant)
    from pipeline.progress import ProgressDisplay
    display = ProgressDisplay(name="Prediction").start()
    try:
        result = predict_bundle(
            bundle_dir=args.bundle, input_path=args.input, output_dir=args.output,
            transform_csv=args.transform_csv, scan_id=args.scan_id, specimen=args.specimen,
            device=args.device, batch_size=args.batch_size,
        )
    except BaseException as exc:
        display.error = f"{type(exc).__name__}: {exc}"
        display.close("INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED")
        raise
    else:
        display.close()
    print(json.dumps(result, default=str, ensure_ascii=False))
    return 0


def handle_score(args):
    from evaluation.score import score_prediction
    manifest = Path(args.prediction_manifest).resolve()
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if metadata.get("scan_id") != args.scan_id:
        raise ValueError("--scan-id differs from the saved prediction manifest.")
    cad_path = args.cad_config
    if cad_path is None:
        candidate = Path(args.ground_truth).resolve().parent / "corrosion_flaws_config.json"
        cad_path = candidate if candidate.is_file() else None
    from pipeline.progress import activity, file_label, show_scores
    with activity("Score saved prediction", File=file_label(args.scan_id)):
        result = score_prediction(
            manifest, args.ground_truth, expected_role=metadata.get("target_role", ""),
            allow_smoke=args.allow_smoke, cad_config_path=cad_path, output_dir=args.output,
        )
        show_scores(args.scan_id, result["metrics"])
    print(f"Scored prediction: {result['score_id']}")
    return 0


def handle_verify(args):
    import unittest
    suite = unittest.defaultTestLoader.discover(str(CODE_ROOT.parent / "tests"), pattern="test_pipeline.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def build_parser():
    parser = argparse.ArgumentParser(description="PECT research pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("collect", "plan", "status", "report"):
        command = sub.add_parser(name)
        command.add_argument("--root", help="Run name or path under project experiments/pect_pipeline (default: main)")
        if name in ("collect", "plan"):
            command.add_argument("--spec", "--config", dest="spec", help="JSON config; defaults to configs/pipeline.json")
        if name == "collect":
            command.add_argument("--resume", action="store_true")
            modes = command.add_mutually_exclusive_group()
            modes.add_argument("--preflight-only", dest="selection_only", action="store_true")
            modes.add_argument("--pilot-only", action="store_true")
            modes.add_argument("--smoke", action="store_true")
            command.add_argument("--dry-run", action="store_true")
        elif name == "plan":
            command.add_argument("--summary", action="store_true")
            command.add_argument("--lock", action="store_true")
        elif name == "status":
            command.add_argument("--detail", action="store_true")
        elif name == "report":
            command.add_argument("--output")
    sub.add_parser("verify", help="Small CPU checks for the current pipeline")
    predict = sub.add_parser("predict")
    predict.add_argument("--bundle", required=True)
    predict.add_argument("--input", required=True)
    predict.add_argument("--output", required=True, help="Prediction artifact directory")
    predict.add_argument("--transform-csv", required=True)
    predict.add_argument("--scan-id")
    predict.add_argument("--specimen", choices=["Corrosion", "Rivet_v1", "Rivet_v2"])
    predict.add_argument("--device", default="cpu")
    predict.add_argument("--batch-size", type=int, default=256)
    predict.add_argument("--mode", choices=["offline"], default="offline")
    predict.add_argument("--variant", choices=["frozen"], default="frozen")
    score = sub.add_parser("score")
    score.add_argument("--prediction-manifest", required=True)
    score.add_argument("--ground-truth", required=True)
    score.add_argument("--scan-id", required=True)
    score.add_argument("--cad-config")
    score.add_argument("--output")
    score.add_argument("--allow-smoke", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command in {"predict", "score", "verify"}:
            return {"predict": handle_predict, "score": handle_score, "verify": handle_verify}[args.command](args)
        from pipeline.cli import handle_collect, handle_plan, handle_report, handle_status
        return {"collect": handle_collect, "plan": handle_plan,
                "report": handle_report, "status": handle_status}[args.command](args)
    except KeyboardInterrupt:
        print("Interrupted; use collect --resume to restore the last checkpoint.", file=sys.stderr)
        return 130
    except ModuleNotFoundError as exc:
        if exc.name == "rich" or str(exc.name).startswith("rich."):
            print(f'Install the progress dependency: "{sys.executable}" -m pip install -r "{CODE_ROOT / "requirements.txt"}"', file=sys.stderr)
        else:
            traceback.print_exc()
        return 1
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
