"""Run an audio file through the home-monitor pipeline and print per-window results.

Separates "what the model thinks of this recording" from "what the speaker->room->mic chain
does": compare the direct file run with a live run of the same audio played into the mic.
Nothing is stored. Usage:  python scripts/diagnose_clip.py path/to/audio.(wav|mp3|m4a|webm)
"""

import argparse
import numpy as np
from infant_cry.inference.home_monitor import MonitorPipeline, service_config
from infant_cry.preprocessing.alignment import SR
from infant_cry.preprocessing.audio import load_audio

SHORT = {"hungry": "hun", "belly_pain": "bel", "burping": "bur", "discomfort": "dis", "tired": "tir"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--max-seconds", type=float, default=600)
    a = p.parse_args()
    cfg = service_config()
    pipe = MonitorPipeline(cfg)
    y, _ = load_audio(a.audio, SR)
    y = y[: int(a.max_seconds * SR)]
    win, hop = int(cfg.window_seconds * SR), int(cfg.hop_seconds * SR)
    agg = pipe.aggregator()
    print(f"{'time':>6}  cry   " + "  ".join(f"{SHORT[k]:>4}" for k in pipe.labels) + "  top")
    for i, start in enumerate(range(0, max(1, len(y) - win + 1), hop)):
        w = y[start : start + win]
        if len(w) < win:
            w = np.pad(w, (0, win - len(w)))
        r = pipe.analyze(w)
        agg.add(i * cfg.hop_seconds, r["cry_probability"], r["probabilities"])
        probs = r["probabilities"]
        cells = "  ".join(f"{probs[k]:4.2f}" if probs else "   -" for k in pipe.labels)
        top = max(probs, key=probs.get) if probs else "(no cry)"
        print(f"{start / SR:6.1f}  {r['cry_probability']:4.2f}  {cells}  {top}")
    s = agg.summary(len(y) / SR + 1e6)  # close all episodes
    d = s["session"]["distribution"]
    print(f"\ncry windows: {s['session']['cry_windows']} / {s['session']['windows']}")
    if d:
        print("overall distribution: " + ", ".join(f"{k} {v:.0%}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
