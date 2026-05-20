from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from .api import app
from .service import ContractorOptimizationService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="abrcs")
    subcommands = parser.add_subparsers(dest="command", required=True)

    train_parser = subcommands.add_parser("train", help="Train the model")
    train_parser.add_argument("--data", type=str, default=None, help="Path to a Kaggle CSV dataset")
    train_parser.add_argument("--target-column", type=str, default="target_cost")
    train_parser.add_argument(
        "--dataset-profile",
        type=str,
        default="construction-resource",
        choices=["construction-resource", "custom"],
        help="Use the construction project resource dataset mapping or provide your own column names",
    )
    train_parser.add_argument("--model-path", type=str, default=None)

    predict_parser = subcommands.add_parser("predict", help="Predict project cost")
    predict_parser.add_argument("--input-json", type=str, required=True)
    predict_parser.add_argument("--model-path", type=str, default=None)

    optimize_parser = subcommands.add_parser("optimize", help="Optimize crew and equipment allocation")
    optimize_parser.add_argument("--input-json", type=str, required=True)
    optimize_parser.add_argument("--model-path", type=str, default=None)

    serve_parser = subcommands.add_parser("serve", help="Run the FastAPI application")
    serve_parser.add_argument("--host", type=str, default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    model_path = Path(args.model_path) if getattr(args, "model_path", None) else None
    service = ContractorOptimizationService(model_path=model_path or ContractorOptimizationService().model_path)

    if args.command == "train":
        dataset_profile = None if args.dataset_profile == "custom" else args.dataset_profile
        artifact = service.train_from_source(args.data, target_column=args.target_column, dataset_profile=dataset_profile)
        print(json.dumps({"metrics": artifact["metrics"], "model_path": str(service.model_path)}, indent=2))
        return

    if args.command == "predict":
        payload = json.loads(args.input_json)
        result = service.predict(payload)
        print(json.dumps(result, indent=2))
        return

    if args.command == "optimize":
        payload = json.loads(args.input_json)
        result = service.optimize(payload)
        print(json.dumps(result, indent=2))
        return

    if args.command == "serve":
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
