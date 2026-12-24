"""Check the revision's saved certificates and measurements without writing files."""
import argparse
import csv
from decimal import localcontext
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import re
import runpy
import statistics
import subprocess
import sys

from check_arithmetic import require, tex_rows

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent.parent / 'replay-fc5fb71' / 'field-universality'


def run(path, *args):
    print(f'\nChecking {path}', flush=True)
    child = subprocess.run([sys.executable, '-B', str(HERE / path), *args],
                           check=True, cwd=HERE, stdout=subprocess.PIPE, text=True)
    print(child.stdout, end='')
    return child.stdout


def check_certified_table(log):
    pattern = r'(\d+) e=(\d+) cells=(\d+) max=-\d+ sparse < 2\^-([\d.]+) dense < 2\^-([\d.]+) total < 2\^-([\d.]+)'
    records = {int(q): [e, count, sparse, dense, total]
               for q, e, count, sparse, dense, total in re.findall(pattern, log)}
    rows = tex_rows('reproducibility.tex', 'tab:replay')
    found = set()
    for name, *row in rows:
        q = int(name.split()[-1]) if name.startswith('Newton') else 0
        require(row == records[q], f'Wrong sparse/dense summary for {name}')
        found.add(q)
    require(found == set(records) == {0, *(2**i for i in range(9))}, 'Missing cases')
    return records


def read_times(folder, sources):
    readme = (folder / 'README.md').read_text(encoding='utf-8')
    for name in [*sources, 'run.py', 'samples.csv']:
        # Git can check source files out with CRLF on Windows.
        data = (folder / name).read_bytes().replace(b'\r\n', b'\n')
        digest = hashlib.sha256(data).hexdigest()
        require(f'{digest}  {name}' in readme, f'Unexpected file {folder/name}')
    times = {}
    with (folder / 'samples.csv').open(newline='') as f:
        for row in list(csv.reader(f))[1:]:
            times.setdefault(row[1], []).append(statistics.median(map(int, row[4:])))
    return times


def check_block_comparison():
    times = read_times(HERE / 'bench/systematic',
                       ['../encode.cpp', '../transpose/transpose.cpp', 'systematic.cpp'])
    med = {case: statistics.median(t) for case, t in times.items()}
    main = (HERE / 'main.tex').read_text(encoding='utf-8')
    abstract = main.split(r'\end{abstract}')[0]
    contributions = main.split(r'\label{sec:contributions}')[1].split(r'\end{itemize}')[0]
    results = (HERE / 'width-coefficient-tradeoff.tex').read_text(encoding='utf-8')
    appendix = (HERE / 'reproducibility.tex').read_text(encoding='utf-8')
    for direction in ('f-', 't-'):
        case = direction+'q64'
        for block in ('rs', 'scaled'):
            base = direction+block
            require(all(a < b for a, b in zip(times[case], times[base], strict=True)),
                    f'Paired comparison with {base}')
            saving = f'{100*(1-med[case]/med[base]):.1f}' + r'\%'
            require(saving in contributions and (block != 'rs' or saving in abstract),
                    f'Missing reported time reduction for {base}: {saving}')
    for case, value in med.items():
        source = appendix if case.startswith('b-') else results
        require(f'${value/1e6:.3f}$' in source, f'Missing median for {case}')
    print('Systematic and Newton comparisons agree with the manuscript.')


def check_measurements(scalar):
    times = read_times(HERE / 'bench', ['encode.cpp'])

    def ms(case):
        t = times[case]
        return [f'{v/1e6:.3f}' for v in (statistics.median(t), min(t), max(t))]

    # The wide module uses a directed Decimal context for its local checks.
    with localcontext():
        wide = runpy.run_path(str(HERE / 'wide/verify.py'))
    expected = {'scaled': [r'>30\%', '2^{-137.56}', ms('scaled')[0]],
                'subset': [r'>12.56\%', '2^{-'+scalar[0][-1]+'}', ms('subset')[0]]}
    for name in ['width-one-results-table.tex', 'wider-results-table.tex']:
        for row in tex_rows(name):
            if name.startswith('width-one'):
                q, d, pct, bound, med, spread = row
                case = 'newton' if q == '1' else 'q'+q
                goal = scalar[int(q)][-1]
                require(spread == '--'.join(ms(case)[1:]), f'Wrong range for {case}')
            else:
                w, q, d, pct, bound, med = row
                case = 'w'+w
                require(wide['CASES'][int(w)] == (int(q), int(d)-1), case)
                goal = str(-wide['TARGET'][int(w)])
            require(bound == '2^{-'+goal+'}' and med == ms(case)[0], f'Wrong row for {case}')
            expected[case] = [pct, bound, med]

    overview = list(tex_rows('technical-overview.tex', 'tab:overview'))
    names = ['scaled', 'newton', 'q64', 'q256', 'w2', 'w4', 'subset']
    require([row[1:] for row in overview] == [expected[c] for c in names], 'Overview table')

    reverse = read_times(HERE / 'bench/transpose', ['../encode.cpp', 'transpose.cpp'])
    rows = list(tex_rows('width-coefficient-tradeoff.tex', 'tab:transpose'))
    order = ['scaled', 'q64', 'newton', 'subset', 'w2', 'w4']
    require(set(reverse) == set(order) and len(rows) == len(order), 'Transpose cases')
    baseline = statistics.median(reverse['scaled'])
    for case, (_, *row) in zip(order, rows):
        t = reverse[case]
        median = statistics.median(t)
        require(row == [f'{median/1e6:.3f}', f'{min(t)/1e6:.3f}--{max(t)/1e6:.3f}',
                        f'{median/baseline:.3f}'], f'Wrong transpose row for {case}')
    print('Source hashes, integer distances, failure exponents and timing tables agree.')


def check_earlier_timings(reference=None):
    """Recompute the four-input timing table from the earlier host."""
    folder = ARCHIVE / 'expander-lift/results/scalar-alphabet-benchmark'
    summary = json.loads((folder / 'summary.json').read_text())
    hashes = (folder / 'machine.txt').read_text(encoding='utf-8')
    sources = ['scalar_alphabet_bench.cpp', 'scan_schedule_bench.cpp',
               'fp128_scan_schedule.h', 'fp128_block4_8.h', 'fp128_small.h',
               'fp128_mul.h', 'encoder_bench.cpp', 'run_scalar_alphabet.sh']
    require(summary['source_hashes_checked'] == sources, 'Historical source list')
    for name in sources:
        digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        require(f'{digest}  {name}' in hashes, name)

    alphabets = (40, 64, 128, 256, 512, 1024, 2048)
    stages = ('local_ms', 'stage0_ms', 'stage1_ms', 'total_ms')

    def load(filename):
        rows = [json.loads(line) for line in (folder / filename).read_text().splitlines()]
        require(sorted(r['q'] for r in rows) == list(alphabets), filename)
        require(all(r['validated'] for r in rows), filename)
        return {r['q']: r for r in rows}

    test, sanitized = load('test.jsonl'), load('sanitize.jsonl')
    require(all(test[q]['checksum'] == sanitized[q]['checksum'] for q in alphabets),
            'Archived boundary tests')
    raw = [load(f'complete-{i}.jsonl') for i in range(6)]
    checksums = []
    for i, cases in enumerate(raw):
        for q in alphabets:
            r = cases[q]
            require((r['k'], r['n'], r['iterations'], r['seed'], r['payload_bytes']) ==
                    (2**20, 2**21, 31, 20260918+i, 100671488), 'Historical parameters')
            checksums.append((r['seed'], q, r['checksum']))
            for key in stages:
                samples = r[key]['samples']
                require(len(samples) == 31 and min(samples) > 0, key)
                require([f(samples) for f in (min, statistics.median, max)] ==
                        [r[key][f] for f in ('min', 'median', 'max')], key)
            for *parts, total in zip(*(r[key]['samples'] for key in stages)):
                # All four times are independently rounded to the nearest ns.
                require(abs(sum(parts)-total) <= 2.01e-6, 'Historical stage times')

    printed = list(tex_rows('small-coefficient-scans.tex', 'tab:small-timing'))
    require(len(printed) == len(alphabets), 'Historical timing rows')
    for q, row in zip(alphabets, printed):
        med = {key: statistics.median(cases[q][key]['median'] for cases in raw)
               for key in stages}
        saved = summary['kernels'][str(q)]
        require(all(saved[key] == med[key] for key in stages), 'Historical medians')
        values = [cases[q]['total_ms']['median'] for cases in raw]
        require(values == saved['process_medians'] and
                [min(values), max(values)] == saved['range_ms'], 'Historical range')
        cells = [v.removeprefix(r'\textbf{').removesuffix('}') for v in row]
        require(cells == [str(q), *(f'{med[key]:.3f}' for key in stages)], f'q={q}')
    print('Earlier four-input timings: 42 processes, 1302 encodings, all table rows agree.')
    if reference:
        actual = [tuple(map(int, line.split())) for line in reference.read_text().splitlines()]
        require(actual == checksums, 'Independent four-input checksums')
        print('Independent reference matched all 42 archived four-input checksums.')


def historical():
    run(ARCHIVE / 'paper/reproduce_results.py')
    for module, stem in [('all_one_renewal_certificate', 'all-one-joint-renewal-r8-e224395'),
                         ('all_one_hadamard_certificate', 'all-one-binary-hadamard-e239075')]:
        folder = ARCHIVE / 'expander-lift'
        result = run(folder / (module+'.py'), '--verify', str(folder/'results'/(stem+'.json')))
        saved = json.loads((folder/'results'/(stem+'-verified.json')).read_text())
        require(json.loads(result) == saved, stem)
    grid = 'numerical-grid-table.tex'
    require((ARCHIVE/'paper'/grid).read_text() == (HERE/grid).read_text(), 'Historical grid')


def bulk():
    # Explicit commands. No execution of command strings from data files.
    ternary = json.loads(run('../scripts/verify_symmetric_ternary.py', '--eta', '0.0001',
                             '--delta', '0.196', '--precision', '80', '--max-boxes', '2000'))
    require(ternary['status'] == 'negative bulk exponent independently verified'
            and F(ternary['certified_upper_bound']) <= F('-3.6177e-7'), 'Ternary cover')
    for prime, delta, eta, boxes, cuts, upper in [
            (5, '1/20', '1/60', '8000', '16', '-1.1386e-6'),
            (7, '9/500', '1/16', '500', '96', '-1.1596e-4')]:
        flags = ['--automorphism-cuts'] if prime == 7 else []
        result = json.loads(run('../scripts/verify_sign_orbit_bulk.py', '--prime', str(prime),
                                '--delta', delta, '--eta', eta, '--max-boxes', boxes,
                                '--maximum-cut-pairs', cuts, '--precision', '80', *flags))
        bound = F(int(result['upper_bound_numerator']), int(result['upper_bound_denominator']))
        require(result['status'] == 'verified negative sign-orbit cover'
                and result['prime'] == prime and bound <= F(upper), f'Cover for prime {prime}')
    print('All three fixed-prime covers meet the printed exponent bounds.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical', action='store_true', help='also check the archived revision')
    parser.add_argument('--bulk', action='store_true', help='also reconstruct fixed-prime bulk covers')
    parser.add_argument('--four-reference', type=Path, metavar='FILE',
                        help='compare independent four-input checksums with the archive')
    args = parser.parse_args()
    run('check_arithmetic.py')
    run('scalar/test_verify.py')
    rows = check_certified_table(run('scalar/verify.py'))
    run('wide/test_verify.py')
    run('wide/verify.py')
    run('four/verify.py')
    run('bench/run.py', 'bench/samples.csv')
    run('bench/comparison.py')
    run('bench/transpose/run.py', 'bench/transpose/samples.csv')
    check_measurements(rows)
    run('bench/systematic/run.py', 'bench/systematic/samples.csv')
    check_block_comparison()
    if args.historical:
        historical()
    if args.historical or args.four_reference:
        check_earlier_timings(args.four_reference)
    if args.bulk:
        bulk()
    print('\nAll selected checks passed.')
