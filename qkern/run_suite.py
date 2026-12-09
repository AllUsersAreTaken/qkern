"""Run the qkern suite and print gate coverage."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

from qkern.gates import KernelReport, run_kernel
from qkern.suite import Case, all_cases


def _status_letters(report: KernelReport) -> str:
    return " ".join({"pass": "P", "fail": "F", "unknown": "?"}[r.status]
                    for r in report.results)


def _short(text: str, width: int = 86) -> str:
    return textwrap.shorten(" ".join(text.split()), width=width, placeholder="...")


def main() -> int:
    cases = all_cases()
    rows = []
    mismatches = 0
    reports: dict[str, KernelReport] = {}

    for case in cases:
        report = run_kernel(case.model)
        reports[case.cid] = report
        first = report.first_failure or "pass"
        ok = first == case.expected
        mismatches += 0 if ok else 1
        rows.append({
            "cid": case.cid,
            "kind": case.kind,
            "expected": case.expected,
            "first": first,
            "ok": ok,
            "statuses": _status_letters(report),
            "message": _short(next((r.message for r in report.results
                                    if r.status != "pass"), "all gates pass")),
            "note": case.note,
        })

    print(f"qkern - {len(cases)}-case suite")
    print("=" * 130)
    print(f"{'ID':<4} {'kind':<7} {'expect':<6} {'first':<6} "
          f"{'gates':<21} {'ok':<3} message")
    print("-" * 130)
    for row in rows:
        print(f"{row['cid']:<4} {row['kind']:<7} {row['expected']:<6} "
              f"{row['first']:<6} {row['statuses']:<15} "
              f"{'yes' if row['ok'] else 'NO':<3} {row['message']}")

    print("\nGate coverage")
    print("=" * 130)
    for gate in ("gate0", "gate1", "gate2", "gate3", "gate4", "gate5", "gate6"):
        caught = [row for row in rows if row["first"] == gate]
        if not caught:
            print(f"{gate}: no case caught by this gate")
        for row in caught:
            print(f"{gate}: {row['cid']} - {row['note']}")
            print(f"        {row['message']}")

    valid = [row for row in rows if row["kind"] == "valid"]
    invalid = [row for row in rows if row["kind"] == "invalid"]
    print("\nSummary")
    print("=" * 130)
    print(f"valid passed: {sum(r['ok'] for r in valid)}/{len(valid)}")
    print(f"invalid caught at the expected gate: "
          f"{sum(r['ok'] for r in invalid)}/{len(invalid)}")
    print(f"mismatches: {mismatches}")

    output = {
        "rows": rows,
        "mismatches": mismatches,
        "reports": {
            cid: {
                "first_failure": report.first_failure,
                "results": [
                    {"gate": r.gate, "status": r.status, "message": r.message,
                     "details": r.details}
                    for r in report.results
                ],
            }
            for cid, report in reports.items()
        },
    }
    path = Path(__file__).with_name("suite_result.json")
    path.write_text(json.dumps(output, indent=2, default=str), encoding="utf-8")
    print(f"wrote {path}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
