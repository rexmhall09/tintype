"""Terminal Darkroom CLI for Tintype. Watch passages develop live in your terminal."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .api import DevelopFrame, Tintype


AMBER = "\033[38;5;215m"
IVORY = "\033[38;5;254m"
DIM = "\033[38;5;242m"
UNDERLINE = "\033[4m"
RESET = "\033[0m"


def _default_model() -> str:
    root = Path(__file__).resolve().parent.parent / "release"
    for candidate in ("portrait", "pocket", "model"):
        local = root / candidate
        if (local / "model.safetensors").exists():
            return str(local)
    return "rexmhall09/tintype-portrait"


def _render_ansi(frame: DevelopFrame) -> str:
    out = []
    for piece, w in zip(frame.tokens, frame.wave_map):
        if w == -1:
            out.append(f"{DIM}░{RESET}")
        elif w == 0:
            out.append(f"{UNDERLINE}{IVORY}{piece}{RESET}")
        elif w == frame.wave:
            out.append(f"{AMBER}{piece}{RESET}")
        else:
            out.append(f"{IVORY}{piece}{RESET}")
    return "".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Develop prose in parallel with Tintype.")
    parser.add_argument(
        "template",
        nargs="?",
        default="The rain stopped just before midnight. [32] Only the brass key remained on the table.",
    )
    parser.add_argument("--model", type=str, default=None, help="Shorthand (pocket, portrait, folio), local path, or Hugging Face repo ID.")
    parser.add_argument("--steps", type=int, default=16, help="Number of parallel developing waves.")
    parser.add_argument("--exposure", type=float, default=0.52, help="Temperature / exposure (0.0-1.10).")
    parser.add_argument("--top-p", type=float, default=0.88, help="Nucleus sampling top-p.")
    parser.add_argument("--repetition-penalty", type=float, default=1.15, help="Repetition penalty.")
    parser.add_argument("--polish-waves", type=int, default=4, help="Multi-token seam + low-confidence polish waves.")
    parser.add_argument("--gap", type=int, default=32, help="Default token width for [...] blanks.")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, mps, or cuda.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-animate", action="store_true")
    args = parser.parse_args()

    model_src = args.model or _default_model()
    tt = Tintype.from_pretrained(model_src, device=args.device)
    t0 = time.time()

    if args.no_animate or not sys.stdout.isatty():
        result = tt.develop(
            args.template,
            gap_tokens=args.gap,
            steps=args.steps,
            temperature=args.exposure,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            polish_waves=args.polish_waves,
            seed=args.seed,
        )
        print(result)
        return

    def on_frame(frame: DevelopFrame) -> None:
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.write(f"{AMBER}TINTYPE{RESET} {DIM}· wave {frame.wave}/{frame.total_waves} · exposure {args.exposure:.2f}{RESET}\n\n")
        sys.stdout.write(_render_ansi(frame) + "\n")
        sys.stdout.flush()
        time.sleep(0.03)

    tt.develop(
        args.template,
        gap_tokens=args.gap,
        steps=args.steps,
        temperature=args.exposure,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        polish_waves=args.polish_waves,
        seed=args.seed,
        on_frame=on_frame,
    )
    dt = time.time() - t0
    sys.stdout.write(f"\n{DIM}Developed in {dt:.2f}s on {tt.device}{RESET}\n")


if __name__ == "__main__":
    main()
