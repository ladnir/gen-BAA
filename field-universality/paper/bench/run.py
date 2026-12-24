"""Collect or summarize the matched forward-encoding experiment."""

import argparse
import csv
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

CASES = ("scaled", "subset", "newton", "double", "q2", "q4", "q8",
         "q16", "q32", "q64", "q128", "q256", "w2", "w4")
SEEDS = range(1, 7)
HEADER = ["seed", "case", "input_digest", "output_digest"] + [
    f"ns_{i+1}" for i in range(31)
]


def schedule():
    for seed in SEEDS:
        start = 5 * ((seed - 1) // 2)
        order = CASES[start:] + CASES[:start]
        for name in order if seed % 2 else reversed(order):
            yield seed, name


def collect(executable, cpu, path):
    os.sched_setaffinity(0, {cpu})
    with path.open("x", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(HEADER)
        for seed, name in schedule():
            print(f"seed {seed}, {name}", file=sys.stderr, flush=True)
            raw = subprocess.check_output([executable.resolve(), name, str(seed)], text=True)
            writer.writerow(raw.strip().split(","))
            output.flush()


def summarize(path):
    times = {name: [] for name in CASES}
    inputs, outputs = {}, {}
    with path.open(newline="") as source:
        data = csv.reader(source)
        if next(data) != HEADER:
            raise ValueError("unexpected header")
        for row, (seed, name) in zip(data, schedule(), strict=True):
            if len(row) != len(HEADER) or row[:2] != [str(seed), name]:
                raise ValueError(f"expected seed {seed}, {name}")
            if inputs.setdefault(seed, row[2]) != row[2]:
                raise ValueError(f"different inputs at seed {seed}")
            outputs[seed, name] = row[3]
            ns = list(map(int, row[4:]))
            if min(ns) <= 0:
                raise ValueError("nonpositive duration")
            times[name].append(median(ns))
    for seed in SEEDS:
        if outputs[seed, "q2"] != outputs[seed, "double"]:
            raise ValueError(f"q=2 implementations disagree at seed {seed}")
    if len(set(inputs.values())) != len(SEEDS):
        raise ValueError("repeated input")

    print("Case       Median      Min      Max      Six process medians (ms)")
    for name, t in times.items():
        ms = [v/1e6 for v in (median(t), min(t), max(t), *t)]
        print(f"{name:8}" + "".join(f"{v:9.3f}" for v in ms))
    print("\nRatio of case median to scaled median and range of paired ratios")
    for name, t in times.items():
        base = times["scaled"]
        paired = [a/b for a, b in zip(t, base)]
        print(f"{name:8} {median(t)/median(base):.4f} [{min(paired):.4f}, {max(paired):.4f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="existing data, or a new file with --run")
    parser.add_argument("--run", type=Path, metavar="EXECUTABLE",
                        help="run one encoder process per case and seed")
    parser.add_argument("--cpu", type=int, default=2)
    args = parser.parse_args()
    if args.run:
        collect(args.run, args.cpu, args.csv)
    summarize(args.csv)
