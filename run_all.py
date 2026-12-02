"""Run all three projects end to end, logging everything to logs/.

    python run_all.py --smoke     # ~5 minutes: every script once with tiny settings, to catch errors
    python run_all.py             # the full overnight run (several hours on a laptop GPU)
    python run_all.py --only 3    # just one project

Every step is resumable: if the laptop restarts, run the same command again and finished work is skipped.
Smoke runs write to *_smoke/ folders, so they never mix with real results.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P1, P2, P3 = "01-few-shot-vocal-tract-segmentation", "02-which-frames-to-label", "03-reading-speech-from-mri"

FULL = {
    "1": [(P1, "pretrain.py"), (P1, "finetune.py"), (P1, "make_figures.py")],
    "2": [(P2, "run.py --base F1M1_2"), (P2, "run.py --base F1234M1234_8"),
          (P2, "make_figures.py --base F1M1_2"), (P2, "make_figures.py --base F1234M1234_8")],
    "3": [(P3, "data.py"), (P3, "train.py --input shape"), (P3, "train.py --input video"),
          (P3, "train.py --input fusion"), (P3, "make_figures.py")],
}
SMOKE = {
    "1": [(P1, "pretrain.py --groups F1M1 --videos 2 --no-matched --epochs 1"),
          (P1, "finetune.py --frames 0 1 --rounds 1 --epochs 1"), (P1, "make_figures.py")],
    "2": [(P2, "run.py --base F1M1_2 --budgets 1 2 --rounds 1 --epochs 1"), (P2, "make_figures.py --base F1M1_2")],
    "3": [(P3, "data.py"), (P3, "train.py --input fusion --folds 2 --seeds 0 --epochs 1"),
          (P3, "train.py --input shape --folds 2 --seeds 0 --epochs 1"), (P3, "make_figures.py")],
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--only", nargs="+", choices=["1", "2", "3"], default=["1", "2", "3"])
    args = p.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    if args.smoke:
        env["RTMRI_SMOKE"] = "1"
    (ROOT / "logs").mkdir(exist_ok=True)
    log_path = ROOT / "logs" / f"run_all{'_smoke' if args.smoke else ''}.log"
    plan = SMOKE if args.smoke else FULL
    summary = []
    with open(log_path, "a", encoding="utf-8") as log:
        def say(msg):
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()

        say(f"\n===== {time.strftime('%Y-%m-%d %H:%M')}  {'SMOKE TEST' if args.smoke else 'FULL RUN'} =====")
        for project in args.only:
            for folder, cmd in plan[project]:
                say(f"\n--- [{project}] {folder}: python {cmd}")
                t0 = time.time()
                proc = subprocess.Popen([sys.executable, *cmd.split()], cwd=ROOT / folder, env=env,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        encoding="utf-8", errors="replace")
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                log.flush()
                minutes = (time.time() - t0) / 60
                ok = proc.wait() == 0
                summary.append(f"{'OK  ' if ok else 'FAIL'} {minutes:6.1f} min  [{project}] {cmd}")
                if not ok:
                    say(f"!!! failed; skipping the rest of project {project}")
                    break
        say("\n===== summary =====\n" + "\n".join(summary) + f"\nlog: {log_path}")
    if any(s.startswith("FAIL") for s in summary):
        sys.exit(1)


if __name__ == "__main__":
    main()
