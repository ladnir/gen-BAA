"""Check or repeat the systematic RS comparison, keeping each campaign separate."""
import argparse
import csv
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CASES = ('f-rs', 'f-scaled', 'f-q64', 't-rs', 't-scaled', 't-q64')
LOCAL = ('b-rs', 'b-newton')
HEADER = ['seed', 'case', 'input_digest', 'output_digest'] + [f'ns_{i+1}' for i in range(31)]


def schedule():
    # Balance positions and preceding cases across seeds, as in bench/transpose.
    for seed in range(1, 7):
        offset = (seed - 1) // 2
        row = [CASES[(i + offset) % 6] for i in (0, 1, 5, 2, 4, 3)]
        for name in row if seed % 2 else reversed(row):
            yield seed, name
    for seed in range(1, 7):
        for name in LOCAL if seed % 2 else reversed(LOCAL):
            yield seed, name


def collect(path, executable, cpu):
    os.sched_setaffinity(0, {cpu})
    with path.open('x', newline='') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(HEADER)
        for seed, name in schedule():
            print(f'seed {seed}, {name}', file=sys.stderr, flush=True)
            raw = subprocess.check_output([executable.resolve(), name, str(seed)], text=True)
            row = raw.strip().split(',')
            if row[:2] != [str(seed), name[2:]]:
                raise ValueError(f'unexpected case {row[:2]}')
            row[1] = name
            writer.writerow(row)
            output.flush()


def summarize(path):
    # The unchanged Newton kernels must reproduce both original digests.
    archived = {}
    for prefix, folder in [('f-', HERE.parent), ('t-', HERE.parent/'transpose')]:
        with (folder/'samples.csv').open(newline='') as source:
            for row in csv.DictReader(source):
                archived[int(row['seed']), prefix+row['case']] = (
                    row['input_digest'], row['output_digest'])
    times = {case: [] for case in CASES + LOCAL}
    with path.open(newline='') as source:
        data = csv.reader(source)
        if next(data) != HEADER:
            raise ValueError('unexpected header')
        for row, (seed, name) in zip(data, schedule(), strict=True):
            if len(row) != len(HEADER) or row[:2] != [str(seed), name]:
                raise ValueError(f'expected seed {seed}, {name}')
            base = 't-scaled' if name.startswith('t-') else 'f-scaled'
            if row[2] != archived[seed, base][0]:
                raise ValueError(f'input mismatch for {seed}, {name}')
            if (seed, name) in archived and tuple(row[2:4]) != archived[seed, name]:
                raise ValueError(f'output mismatch for {seed}, {name}')
            ns = list(map(int, row[4:]))
            if min(ns) <= 0:
                raise ValueError('nonpositive duration')
            times[name].append(median(ns))

    print('Case       Median      Min      Max      Six process medians (ms)')
    for name, t in times.items():
        ms = [v/1e6 for v in (median(t), min(t), max(t), *t)]
        print(f'{name:8}' + ''.join(f'{v:9.3f}' for v in ms))
    for prefix in ('f-', 't-', 'b-'):
        for suffix in (('newton',) if prefix == 'b-' else ('scaled', 'q64')):
            name = prefix + suffix
            case, base = times[name], times[prefix+'rs']
            ratios = [a/b for a, b in zip(case, base, strict=True)]
            print(f'{name} / {prefix}rs: {median(case)/median(base):.4f} '
                  f'[{min(ratios):.4f}, {max(ratios):.4f}]')
    return times


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--run', type=Path, metavar='EXECUTABLE')
    parser.add_argument('--cpu', type=int, default=2)
    args = parser.parse_args()
    if args.run:
        collect(args.csv, args.run, args.cpu)
    summarize(args.csv)
