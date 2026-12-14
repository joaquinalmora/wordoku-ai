"""Replay frozen policies on the public demo, without reopening the test set."""

import argparse
import json
from pathlib import Path
import sys

from wordoku_ai.benchmark import (
    MANIFEST,
    artifact,
    check_replay_sources,
    evaluate_suite,
    load_manifest,
    read,
    verified,
)
from wordoku_ai.data import load_jsonl


def frozen_result(path):
    manifest = load_manifest(path)
    receipt = read(path.with_name("receipt.json"))
    result = read(verified(receipt["test"]))["results"]["mlp-adaptive"]
    settings = demo_configs(manifest, ["mlp-adaptive"])[0]["settings"]
    if any(result[key] != value for key, value in settings.items()):
        raise ValueError("recorded solver conflicts with frozen settings")
    widths = " / ".join(str(attempt[0]) for attempt in settings["adaptive_attempts"])
    return dict(
        source_path=str(path),
        model=manifest["checkpoint"],
        checkpoint_provenance=manifest["checkpoint_provenance"],
        result=result,
        solver=dict(**settings, temperature=manifest["temperature"]),
        summary="Adaptive beam " + widths,
    )


def demo_configs(manifest, names):
    configs = {spec["name"]: spec for spec in manifest["configs"]}
    if not set(names) <= configs.keys():
        raise ValueError(f"unknown config, choose from {', '.join(configs)}")
    return [configs[name] for name in names]


def main(argv=None, *, sweep=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=MANIFEST, type=Path)
    parser.add_argument("--config", action="append", help="Frozen policy name, e.g. mlp-beam8")
    parser.add_argument("--output-path", type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        warning = check_replay_sources(manifest)
        configs = (
            demo_configs(manifest, args.config)
            if args.config
            else (manifest["configs"] if sweep else demo_configs(manifest, ["mlp-adaptive"]))
        )
        records = list(load_jsonl(verified(manifest["demo"])))
        results = evaluate_suite(records, configs, {"mlp": manifest["checkpoint"]})
        payload = dict(
            manifest=artifact(args.manifest),
            checkpoint=manifest["checkpoint"],
            checkpoint_provenance=manifest["checkpoint_provenance"],
            dataset=manifest["demo"],
            configs=configs,
            results=results,
        )
        if warning:
            payload["source_warning"] = warning
        if len(configs) == 1:
            payload["result"] = results[configs[0]["name"]]
        if args.output_path:
            args.output_path.write_text(json.dumps(payload, indent=2) + "\n")
        for name, row in results.items():
            print(
                f"{name} solved {row['solved_count']}/{len(records)} demo puzzles "
                f"with {row['total_nodes_expanded']} expansions and {row['total_model_calls']} model calls."
            )
    except (OSError, ValueError, ModuleNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
