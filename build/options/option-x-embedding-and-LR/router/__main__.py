"""Command line: route one message, or start an interactive prompt.

    python -m router "Plan the architecture for a multi-tenant SaaS app"
    python -m router --models models.json "Fix the typo in the README"
    python -m router --json input.json          # full input object, as in PLAN.md
    python -m router                            # interactive: type messages, Ctrl+C to quit
"""

from __future__ import annotations

import argparse
import json
import sys

from .config import DEFAULT_MODELS
from .router import Router


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m router")
    ap.add_argument("message", nargs="?", help="the user message to route")
    ap.add_argument("--models", help="JSON file with a list of {model, tier}")
    ap.add_argument("--json", dest="json_file", help="JSON file with the full input object")
    args = ap.parse_args()

    router = Router()
    models = DEFAULT_MODELS
    if args.models:
        with open(args.models, encoding="utf-8") as f:
            models = json.load(f)

    if args.json_file:
        with open(args.json_file, encoding="utf-8") as f:
            data = json.load(f)
        data = data.get("input", data)
        print(json.dumps(router.choose(data), indent=2))
        return

    if args.message:
        print(json.dumps(router.choose({"message": args.message, "role": "user", "models": models}), indent=2))
        return

    print("Type a message and press Enter (Ctrl+C to quit).")
    try:
        for line in sys.stdin:
            if line.strip():
                print(json.dumps(router.choose({"message": line.strip(), "models": models}), indent=2))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
