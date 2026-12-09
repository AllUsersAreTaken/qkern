"""The seven gate reports for a spec, for the design half."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from qkern.gates import run_kernel
from qkern.q2d import build_from_spec
from qkern.units import to_ghz, to_mhz


def show(entry: dict) -> dict:
    spec = entry["spec"]
    name = entry.get("id", "try")
    model = build_from_spec(spec, name)
    report = run_kernel(model)
    shot = 5.0 / model.kappa * 1e6 if model.kappa else float("inf")
    print(f"== {name}  {entry.get('note', '')}")
    print(f"   f_r {to_ghz(model.omega_r):.2f} GHz  kappa {to_mhz(model.kappa):.2f} MHz  "
          f"g {to_mhz(model.g):.1f} MHz  delta {to_mhz(model.delta):.0f} MHz")
    print(f"   chi {to_mhz(model.chi):+.2f} MHz  Purcell {model.purcell_t1 * 1e6:.1f} us  "
          f"T1 {model.t1 * 1e6:.1f} us  photons {model.n_thermal_resonator:.2e}  "
          f"shot {shot:.2f} us")
    for result in report.results:
        print(f"   {result.gate}: {result.status:<4} {result.message[:80]}")
        for issue in result.details.get("issues", [])[1:]:
            print(f"            also {issue[:72]}")
    print(f"   verdict: {report.first_failure or 'pass'}")
    return {"id": name, "verdict": report.first_failure or "pass",
            "chi_mhz": to_mhz(model.chi),
            "purcell_us": model.purcell_t1 * 1e6, "shot_us": shot}


def main(argv: list[str]) -> int:
    path = Path(argv[0] if argv else "q2d_session.json")
    entries = json.loads(path.read_text(encoding="utf-8"))
    rows = [show(entry) for entry in entries]
    out = path.with_name("q2d_session_log.json")
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nwrote {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
