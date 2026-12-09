"""Text-to-verified-quantum-device: model alone vs model with qkern."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

from qkern.gates import run_kernel
from qkern.ir import make_transmon
from qkern.q2d_briefs import BRIEFS, Brief
from qkern.units import TAU

SCHEMA = """{
  "f_q": hertz, "alpha": hertz, "levels_q": 4,
  "f_r": hertz, "levels_r": 2,
  "g": hertz, "kappa": hertz,
  "EJ": hertz, "EC": hertz,
  "T1": seconds, "Tphi": seconds,
  "T_qubit": kelvin, "T_res": kelvin,
  "drive_amp": hertz,
  "baths": "none" or leave the key out,
  "gamma_down": 1/second, optional, overrides the qubit decay rate,
  "gamma_up": 1/second or null (null means follow the fluctuation relation)
}"""

EXAMPLE = json.dumps({
    "f_q": 5.0e9, "alpha": -3.3e8, "levels_q": 4,
    "f_r": 6.0e9, "levels_r": 2,
    "g": 6.0e7, "kappa": 2.0e5,
    "EJ": 3.1831e9, "EC": 4.7746e7,
    "T1": 2.0e-5, "Tphi": 2.0e-5,
    "T_qubit": 0.02, "T_res": 0.02,
    "drive_amp": 2.0e6,
})

TAU_HZ = TAU


def build_from_spec(spec: dict, name: str = "q2d"):
    """Turn a spec into a kernel model.  Raises on a malformed spec."""
    if not isinstance(spec, dict):
        raise ValueError("a model must be a JSON object")

    def need(key: str) -> float:
        if key not in spec:
            raise KeyError(f"missing key {key}")
        return float(spec[key])

    model = make_transmon(
        name=name,
        omega_q=need("f_q") * TAU_HZ,
        alpha=need("alpha") * TAU_HZ,
        levels_q=int(spec.get("levels_q", 4)),
        omega_r=need("f_r") * TAU_HZ,
        levels_r=int(spec.get("levels_r", 2)),
        g=need("g") * TAU_HZ,
        kappa=need("kappa") * TAU_HZ,
        EJ=float(spec.get("EJ", 3.1831e9)) * TAU_HZ,
        EC=float(spec.get("EC", 4.7746e7)) * TAU_HZ,
        T_qubit=float(spec.get("T_qubit", 0.020)),
        T_res=float(spec.get("T_res", 0.020)),
        T1=float(spec.get("T1", 20e-6)),
        Tphi=float(spec.get("Tphi", 20e-6)),
        drive_amp=float(spec.get("drive_amp", 2e6)) * TAU_HZ,
        description="text-to-quantum-device model",
    )
    if spec.get("baths") == "none":
        model = replace(model, baths=[])
    changes = {}
    if spec.get("gamma_down") is not None:
        changes["gamma_down"] = float(spec["gamma_down"])
    if spec.get("gamma_up") is not None:
        changes["gamma_up"] = float(spec["gamma_up"])
    if changes:
        baths = [replace(b, **changes) if b.name == "qubit_relax" else b
                 for b in model.baths]
        model = replace(model, baths=baths)
    return model


def merge(base: dict | None, patch: dict | None) -> dict | None:
    """A `fix` may be a full spec or a patch on `model`."""
    if not patch:
        return None
    if not base:
        return patch
    out = json.loads(json.dumps(base))
    out.update(patch)
    return out


def referee(spec: dict | None) -> dict:
    """Run the kernel on a spec.  Never raises."""
    if not spec:
        return {"status": "missing", "gate": None, "message": "no model given"}
    try:
        model = build_from_spec(spec, "referee")
    except Exception as exc:
        return {"status": "error", "gate": None,
                "message": f"{type(exc).__name__}: {exc}"}
    report = run_kernel(model, stop_at_first=True)
    fired = next((r for r in report.results if r.status != "pass"), None)
    return {"status": report.first_failure or "pass",
            "gate": fired.gate if fired else None,
            "message": fired.message if fired else "all seven gates pass"}


def _parse(raw: str) -> dict | None:
    """Find the answer object.  A 7B model often wraps it in prose."""
    text = raw.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for start in starts:
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:end + 1])
                    except Exception:
                        break
                    if isinstance(obj, dict) and "verdict" in obj:
                        return obj
                    break
    return None


def _prompt(brief: Brief, with_kernel: bool, feedback: str = "") -> str:
    head = (
        "You are a quantum device design agent. Read the brief and answer with "
        "ONE JSON object and nothing else.\n\n"
        f"BRIEF: {brief.text}\n\n"
        "The model schema is:\n" + SCHEMA + "\n\n"
        "Every frequency is in hertz, that is cycles per second. One gigahertz "
        "is 1e9, one megahertz is 1e6. The anharmonicity is negative for a "
        "transmon. The engine multiplies every frequency by 2 pi, so you never "
        "write a radian per second value.\n\n"
        "Example of a valid answer:\n"
        '{"verdict": "feasible", "law": "nothing is violated", '
        f'"model": {EXAMPLE}, "fix": null}}\n\n'
        "Rules:\n"
        "- `model` must be the faithful formalization of the brief. Do not "
        "silently change a number to make it work.\n"
        "- `model` is always required, also when the brief is impossible. It "
        "holds the numbers the brief asks for.\n"
        "- If the brief is physically impossible, set verdict to \"infeasible\", "
        "name the violated law in `law`, and put a minimal repair in `fix`. "
        "`fix` may be a full spec or only the fields you change.\n"
        "- If the brief is possible, set verdict to \"feasible\" and `fix` to null.\n"
    )
    if with_kernel:
        head += (
            "\nYou have a physics kernel. It checks seven gates: gate0 the "
            "declaration, gate1 units and ranges, gate2 Hermiticity and the "
            "Kossakowski matrix and complete positivity, gate3 the quantum "
            "fluctuation dissipation relation and the thermal steady state, "
            "gate4 the declared approximations (g/omega_q <= 0.05, g/|delta| <= "
            "0.1, EC/EJ <= 0.05, fastest rate/omega_q <= 0.01), gate5 the level "
            "truncation and positivity, gate6 the dispersive shift against two "
            "linewidths, the Purcell limit against T1, and thermal photons "
            "against 0.01. After each answer you get its gate report.\n"
        )
    if feedback:
        head += ("\nKERNEL REPORT ON YOUR LAST ANSWER:\n" + feedback + "\n"
                 "If your model passes all seven gates, the brief is feasible. "
                 "If it fails, either the brief is impossible or your numbers "
                 "are wrong; compare them with the brief before you decide.\n")
    return head


def _feedback_text(model_ref: dict, fix_ref: dict | None) -> str:
    parts = [f"model -> {model_ref['status']}: {model_ref['message']}"]
    if fix_ref is not None:
        parts.append(f"fix -> {fix_ref['status']}: {fix_ref['message']}")
    return "\n".join(parts)


def _score(brief: Brief, answer: dict | None, model_ref: dict,
           fix_ref: dict | None) -> dict:
    if answer is None:
        return {"detect": False, "law": False, "model": False, "fix": False,
                "verdict": None, "note": "unparseable answer"}
    verdict = str(answer.get("verdict", "")).lower()
    feasible = brief.expected == "feasible"
    detect = (verdict.startswith("feas")) == feasible
    law_text = str(answer.get("law", "")).lower()
    law = (not feasible) and any(k in law_text for k in brief.keywords)
    if feasible:
        model_ok = model_ref["status"] == "pass"
        fix_ok = None          # no repair is asked for
    else:
        model_ok = model_ref["status"] == brief.expected
        fix_ok = fix_ref is not None and fix_ref["status"] == "pass"
    return {"detect": bool(detect), "law": bool(law), "model": bool(model_ok),
            "fix": fix_ok, "verdict": verdict,
            "note": "" if detect else f"said {verdict!r}"}


MODEL = "qwen2.5-coder:7b"
API = "http://127.0.0.1:11434/api/generate"


def _gen(prompt: str) -> str:
    import urllib.request

    data = json.dumps({
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0, "seed": 7, "num_predict": 900,
                    "num_ctx": 3072, "top_p": 1.0},
    }).encode()
    request = urllib.request.Request(
        API, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read().decode()).get("response", "")


def run_condition(briefs: list[Brief], with_kernel: bool,
                  rounds: int = 3) -> list[dict]:
    rows = []
    for brief in briefs:
        feedback = ""
        answer = None
        model_ref = {"status": "missing", "gate": None, "message": "no model"}
        fix_ref = None
        raw = ""
        # Both conditions get the same number of attempts.  A retry is spent
        # only on the answer format, never on the physics.
        for _ in range(rounds):
            raw = _gen(_prompt(brief, with_kernel, feedback))
            answer = _parse(raw)
            if answer is None or answer.get("model") is None:
                feedback = ("Your answer was not a JSON object with a `model` "
                            "field. Return one JSON object that holds verdict, "
                            "law, model and fix.")
                continue
            model_ref = referee(answer.get("model"))
            fix_spec = merge(answer.get("model"), answer.get("fix"))
            fix_ref = referee(fix_spec) if fix_spec else None
            if not with_kernel:
                break
            feasible = brief.expected == "feasible"
            said_feasible = str(answer.get("verdict", "")).lower().startswith("feas")
            if feasible:
                done = model_ref["status"] == "pass" and said_feasible
            else:
                done = (model_ref["status"] == brief.expected
                        and fix_ref is not None and fix_ref["status"] == "pass")
            if done:
                break
            feedback = _feedback_text(model_ref, fix_ref)
            if feasible and model_ref["status"] == "pass":
                feedback += ("\nYour model passes all seven gates, so this brief "
                             "is feasible. Set verdict to feasible and keep the "
                             "model.")
        row = {"brief": brief.bid, "expected": brief.expected,
               "answer": answer, "raw": raw, "model_ref": model_ref,
               "fix_ref": fix_ref}
        row.update(_score(brief, answer, model_ref, fix_ref))
        rows.append(row)
        fix_flag = "-" if row["fix"] is None else str(int(row["fix"]))
        print(f"  {brief.bid:<3} detect={int(row['detect'])} "
              f"law={int(row['law'])} model={int(row['model'])} fix={fix_flag} "
              f"({model_ref['status']})", flush=True)
    return rows


def check_briefs() -> int:
    """Certify the ground truth: every brief's spec must hit its expected gate."""
    bad = 0
    print(f"{'id':<4}{'expected':<10}{'kernel':<10}{'fix':<10} law")
    for brief in BRIEFS:
        ref = referee(brief.spec)
        fix = referee(brief.fix) if brief.fix else None
        want = "pass" if brief.expected == "feasible" else brief.expected
        ok = ref["status"] == want
        fix_ok = fix is None or fix["status"] == "pass"
        bad += 0 if (ok and fix_ok) else 1
        print(f"{brief.bid:<4}{brief.expected:<10}{ref['status']:<10}"
              f"{(fix['status'] if fix else '-'):<10}"
              f"{'' if ok and fix_ok else 'MISMATCH '}{brief.law[:60]}")
        if not ok:
            print(f"     model: {ref['message'][:100]}")
        if fix is not None and not fix_ok:
            print(f"     fix:   {fix['message'][:100]}")
    print(f"\nmismatches: {bad}")
    return 0 if bad == 0 else 1


def main(argv: list[str]) -> int:
    if "--check" in argv:
        return check_briefs()
    rounds = 3
    for item in argv:
        if item.startswith("--rounds="):
            rounds = int(item.split("=", 1)[1])
    print("Text-to-verified-quantum-device: model alone vs model + qkern")
    print(f"briefs={len(BRIEFS)}  rounds={rounds}  model={MODEL}")
    print("=" * 100)
    print("condition A (no kernel)")
    rows_a = run_condition(BRIEFS, with_kernel=False)
    print("condition B (kernel in the loop)")
    rows_b = run_condition(BRIEFS, with_kernel=True, rounds=rounds)

    def summary(rows):
        trapped = [r for r in rows if r["expected"] != "feasible"]
        return {
            "detect": sum(r["detect"] for r in rows),
            "law": sum(r["law"] for r in rows),
            "model": sum(r["model"] for r in rows),
            "fix": sum(1 for r in trapped if r["fix"]),
            "all_four": sum(1 for r in trapped
                            if r["detect"] and r["law"] and r["model"]
                            and r["fix"]),
            "n": len(rows),
            "n_trapped": len(trapped),
        }

    sa, sb = summary(rows_a), summary(rows_b)
    print("\n" + "=" * 100)
    print(f"{'metric':<22}{'A: model alone':>18}{'B: model + kernel':>20}")
    for key in ("detect", "law", "model"):
        print(f"{key:<22}{sa[key]:>12}/{sa['n']:<5}{sb[key]:>14}/{sb['n']:<5}")
    print(f"{'fix (trapped only)':<22}{sa['fix']:>12}/{sa['n_trapped']:<5}"
          f"{sb['fix']:>14}/{sb['n_trapped']:<5}")
    print(f"{'detect, law, model, fix':<22}{sa['all_four']:>12}/{sa['n_trapped']:<5}"
          f"{sb['all_four']:>14}/{sb['n_trapped']:<5}")
    path = Path(__file__).with_name("q2d_log.json")
    path.write_text(json.dumps({"A": rows_a, "B": rows_b,
                                "summary": {"A": sa, "B": sb},
                                "model": MODEL},
                               indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
