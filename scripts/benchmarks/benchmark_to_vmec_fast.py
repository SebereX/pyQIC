#!/usr/bin/env python3
"""Benchmark online DB configurations; setup/downloads are outside timings.

Run from the repository root, e.g.:
    OPENBLAS_NUM_THREADS=1 python scripts/benchmarks/benchmark_to_vmec_fast.py \
        --repeats 3 --output /tmp/to_vmec_fast.json

The legacy default needs permission to start multiprocessing workers and its
local manager socket. No VMEC installation is required. JSON includes individual
timings as well as medians, machine details, and numerical differences.
"""

import argparse
import contextlib
from copy import copy
import io
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qic import Qic


def timed(function, repeats):
    """Return the last result and all wall times; report the median separately."""
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = function()
        samples.append(perf_counter() - start)
    return result, {'median_s': float(np.median(samples)), 'samples_s': samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', default=['N1_009_0114', 'N2_102_0215', 'N3_369_0185'])
    parser.add_argument('--radii', nargs='+', type=float, default=[.02, .05])
    parser.add_argument('--ntheta', type=int, default=20)
    parser.add_argument('--nphi', type=int, help='Override the database resolution')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, default=Path('/tmp/to_vmec_fast.json'))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    results = {'environment': {
        'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__,
        'platform': platform.platform(), 'cpu_count': os.cpu_count(),
        'blas_threads': os.environ.get('OPENBLAS_NUM_THREADS'),
        'ntheta': args.ntheta, 'repeats': args.repeats,
        'baseline': 'Frenet_to_cylindrical_reference (unmodified pre-fix implementation)',
        'note': 'Downloads and Qic construction excluded. Fast warmup excluded; no JIT or persistent geometry cache.'},
        'cases': []}
    with tempfile.TemporaryDirectory(prefix='pyqic-vmec-bench-') as tmp:
        for name in args.cases:
            kwargs = {} if args.nphi is None else {'nphi': args.nphi}
            q = Qic.from_db(name, online=True, **kwargs)
            # Keep historical timings comparable after safety fixes to the
            # normal API. A separate instance also keeps Fourier state apart.
            reference_q = copy(q)
            reference_q.Frenet_to_cylindrical = reference_q.Frenet_to_cylindrical_reference
            for r in args.radii:
                row = {'name': name, 'r': r, 'nphi': int(q.nphi), 'nfp': int(q.nfp),
                       'order': q.order, 'half_helicity': bool(q.flag_half), 'lasym': bool(q.lasym)}
                q.Frenet_to_cylindrical_fast(r, args.ntheta)
                # Time conversion alone first, so multiprocessing overhead and
                # the speed of the root search can be compared independently
                # of Fourier conversion, provenance lookup and file writing.
                reference, row['conversion_parallel'] = timed(
                    lambda: reference_q.Frenet_to_cylindrical(r, args.ntheta), args.repeats)
                serial, row['conversion_serial'] = timed(
                    lambda: reference_q.Frenet_to_cylindrical(r, args.ntheta, parallel=False), args.repeats)
                fast, row['conversion_fast'] = timed(
                    lambda: q.Frenet_to_cylindrical_fast(r, args.ntheta), args.repeats)
                row['max_abs_error_vs_parallel'] = {
                    key: float(np.max(np.abs(a - b)))
                    for key, a, b in zip(['R', 'Z', 'phi0'], fast, reference)}
                row['max_abs_error_vs_serial'] = {
                    key: float(np.max(np.abs(a - b)))
                    for key, a, b in zip(['R', 'Z', 'phi0'], fast, serial)}
                params = {'ntor': min(int(q.nphi / 2), 100)}
                with contextlib.redirect_stdout(io.StringIO()):
                    _, row['export_original'] = timed(
                        lambda: reference_q.to_vmec(Path(tmp) / 'input.original', r=r,
                                          ntheta=args.ntheta, params=dict(params)), args.repeats)
                old_modes = {key: np.copy(getattr(reference_q, key)) for key in ['RBC', 'RBS', 'ZBC', 'ZBS']}
                _, row['export_fast'] = timed(
                    lambda: q.to_vmec_fast(Path(tmp) / 'input.fast', r=r,
                                           ntheta=args.ntheta, params=params), args.repeats)
                row['max_abs_fourier_error'] = max(
                    float(np.max(np.abs(getattr(q, key) - value))) for key, value in old_modes.items())
                for kind, old, new in [('conversion_speedup_vs_parallel', 'conversion_parallel', 'conversion_fast'),
                                       ('conversion_speedup_vs_serial', 'conversion_serial', 'conversion_fast'),
                                       ('export_speedup', 'export_original', 'export_fast')]:
                    row[kind] = row[old]['median_s'] / row[new]['median_s']
                # Scientific tolerances, not timing assertions: reference DB
                # frame callables can have tiny discontinuities at phi=0.
                if max(row['max_abs_error_vs_parallel'][k] for k in ['R', 'Z']) > 1e-7:
                    raise AssertionError(f'Surface disagreement for {name}, r={r}: {row}')
                if row['max_abs_fourier_error'] > 1e-8:
                    raise AssertionError(f'Fourier disagreement for {name}, r={r}: {row}')
                results['cases'].append(row)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(results, indent=2) + '\n')
                print(f'{name} r={r:g}: conversion '
                      f'{row["conversion_parallel"]["median_s"]:.4f} -> '
                      f'{row["conversion_fast"]["median_s"]:.4f} s '
                      f'({row["conversion_speedup_vs_parallel"]:.1f}x), export '
                      f'{row["export_original"]["median_s"]:.4f} -> '
                      f'{row["export_fast"]["median_s"]:.4f} s '
                      f'({row["export_speedup"]:.1f}x), '
                      f'max Fourier error {row["max_abs_fourier_error"]:.2e}', flush=True)
    print(f'Results: {args.output}')


if __name__ == '__main__':
    main()
