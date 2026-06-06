from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.eval_sources import validate_eval_sources


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate eval question gold_sources against local files.")
    parser.add_argument("--eval", default="data/eval_questions.jsonl", help="Path to eval JSONL.")
    args = parser.parse_args()

    report = validate_eval_sources(args.eval, repo_root=ROOT)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    if not report.is_valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
