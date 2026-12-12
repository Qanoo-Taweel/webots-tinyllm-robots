"""Fly every sentence in eval/sitl_commands.tsv in ArduCopter SITL and score it.

    (simulator running, see README)   python ardupilot/evaluate_sitl.py

A run counts as a success when
  1. the tiny LM wrote exactly the expected plan (the gold DSL in the .tsv file),
  2. the course code (kontrol.py) finished every takeoff / goto / land without an error, and
  3. the flown path stayed within 3 m of the planned path (horizontal).
Writes eval/sitl/<n>.csv (flown paths) and eval/sitl_results.json.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from llm_flight import FlightLog, fly, plan_to_steps, request_position_stream, wait_for_vehicle  # noqa: E402
from plot_flight import load, path_error  # noqa: E402
from tinyllm.dsl import parse_dsl  # noqa: E402
from tinyllm.runtime import CommandParser  # noqa: E402

MAX_PATH_ERROR = 3.0  # metres


def main():
    tsv = os.path.join(ROOT, "eval", "sitl_commands.tsv")
    cases = [l.rstrip("\n").split("\t") for l in open(tsv, encoding="utf-8") if l.strip()]
    out_dir = os.path.join(ROOT, "eval", "sitl")
    os.makedirs(out_dir, exist_ok=True)
    parser = CommandParser()
    import kontrol as k
    wait_for_vehicle(k)
    request_position_stream(k)

    results = []
    for i, (text, gold) in enumerate(cases, 1):
        plan = parser.drone(text)
        plan_ok = plan["actions"] == parse_dsl(gold)
        steps = plan_to_steps(plan["actions"])
        log_path = os.path.join(out_dir, f"{i:02d}.csv")
        print(f"\n=== {i}/{len(cases)} \"{text}\" -> {plan['dsl']}  ({'correct' if plan_ok else 'WRONG, expected ' + gold})")
        log = FlightLog(k.vehicle, log_path)
        flown, err, seconds = True, "", 0.0
        try:
            seconds = fly(k, steps, log)
        except RuntimeError as e:
            flown, err = False, str(e)
            print("flight failed:", e)
            try:
                k.land()
            except RuntimeError:
                pass
        finally:
            log.close()
        mean_e, max_e = path_error(load(log_path))
        ok = plan_ok and flown and max_e <= MAX_PATH_ERROR
        results.append({"command": text, "expected": gold, "tiny_lm": plan["dsl"], "source": plan["source"],
                        "plan_correct": plan_ok, "flight_completed": flown, "error": err,
                        "seconds": round(seconds, 1), "path_error_mean_m": round(mean_e, 2),
                        "path_error_max_m": round(max_e, 2), "success": ok, "log": f"eval/sitl/{i:02d}.csv"})
        print(f"    plan {'ok' if plan_ok else 'WRONG'} | flight {'ok' if flown else 'FAILED'} | "
              f"path error mean {mean_e:.2f} m max {max_e:.2f} m | {'SUCCESS' if ok else 'FAIL'}")
        time.sleep(2)

    n_ok = sum(r["success"] for r in results)
    summary = {"runs": len(results), "success": n_ok, "success_rate": n_ok / len(results),
               "plan_accuracy": sum(r["plan_correct"] for r in results) / len(results),
               "flights_completed": sum(r["flight_completed"] for r in results),
               "mean_path_error_m": round(sum(r["path_error_mean_m"] for r in results) / len(results), 2),
               "worst_path_error_m": max(r["path_error_max_m"] for r in results),
               "simulator": "ArduCopter SITL (course copter.parm), driven by the course kontrol.py",
               "results": results}
    with open(os.path.join(ROOT, "eval", "sitl_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    with open(os.path.join(ROOT, "docs", "model", "sitl.js"), "w", encoding="utf-8") as f:
        f.write("window.TINYLLM_SITL=" + json.dumps(summary, ensure_ascii=False) + ";\n")
    print(f"\nSUCCESS {n_ok}/{len(results)}  ->  eval/sitl_results.json, docs/model/sitl.js")


if __name__ == "__main__":
    main()
