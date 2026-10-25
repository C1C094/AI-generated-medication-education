from __future__ import annotations

import argparse
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Local mock demonstration using entirely fictional data")
    parser.add_argument("--mock", action="store_true", help="Run the local demonstration without external API calls")
    args = parser.parse_args()
    if not args.mock:
        parser.error("The public demonstration supports --mock only")
    patient = json.loads((HERE / "synthetic_patient.json").read_text(encoding="utf-8"))
    evidence = json.loads((HERE / "synthetic_evidence.json").read_text(encoding="utf-8"))
    edits = json.loads((HERE / "synthetic_review_edits.json").read_text(encoding="utf-8"))
    draft = {"topics": evidence["education_topics"], "reminders": ["Keep a water bottle nearby."]}
    revised = {**draft, **edits, "approval_state": "approved"}
    result = {"synthetic_case": patient["case_label"], "draft": draft, "reviewed_output": revised,
              "external_api_called": False, "status": "mock_complete"}
    output = HERE / "expected_output.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Mock demonstration complete: {output.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
