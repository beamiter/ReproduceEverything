#!/usr/bin/env python3
"""Compare Ape-X review bundles without reading private runs or loading models."""

import argparse
from decimal import Decimal, DecimalException, Inexact, localcontext
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.dont_write_bytecode = True

if __package__:
    from .apex_audit import read_reference, verified_bundle
    from .apex_run import UPDATES
else:
    from apex_audit import read_reference, verified_bundle
    from apex_run import UPDATES


def difference(value, baseline):
    """Subtract printed decimal tokens exactly. Never round away a discrepancy."""
    if value.endswith('/128'):
        return f'{int(value[:-4]) - int(baseline[:-4])}/128'
    try:
        # The trace reader already limits each attempt to 65536 bytes.
        # Do not expand arbitrary exponents into giant fixed-point strings.
        with localcontext() as context:
            context.prec = 65536
            context.traps[Inexact] = True
            delta = Decimal(value) - Decimal(baseline)
            return str(delta) if delta else '0'
    except DecimalException:
        # The original tokens still permit comparison outside Decimal's range.
        return None


def conflict_at(row, traces, reference):
    """Group identical lines and retain only fields whose original text differs."""
    groups = {}
    for index, trace in enumerate(traces, 1):
        if row in trace:
            groups.setdefault(trace[row], []).append(index)
    expected = reference.get(row)
    if expected is not None:
        groups.setdefault(expected, [])
    if len(groups) < 2:
        return None

    # The supervisor has already checked the exact shape of each record.
    columns = [dict(word.split('=', 1) for word in line.decode('ascii').split() if '=' in word)
               for line in groups]
    base = list(groups).index(expected) if expected is not None else 0
    fields = []
    for name, baseline in columns[base].items():
        values = [column[name] for column in columns]
        if len(set(values)) > 1:
            deltas = None if name == 'sha256' else [difference(v, baseline) for v in values]
            fields.append(dict(name=name, values=values, deltas=deltas))
    kind = 'update' if row <= UPDATES else ('payout' if row == UPDATES + 1 else 'completion')
    return dict(row=row, kind=kind, update=row if row <= UPDATES else None,
                baseline_group=base + 1, fields=fields,
                groups=[dict(records=indices, reference=line == expected,
                             line_sha256=sha256(line + b'\n').hexdigest())
                        for line, indices in groups.items()])


def first_conflict(traces, reference):
    """Scan by position so a later input can still reveal the earliest difference."""
    for row in range(1, max(map(len, traces)) + 1):
        conflict = conflict_at(row, traces, reference)
        if conflict:
            return conflict
    return None


def add_pairs(report, traces, reference):
    """Compare each pair from row 1, independent of discrepancies in other records."""
    sources = [(record['index'], trace, record['status'] == 'complete')
               for record, trace in zip(report['records'], traces)]
    if reference:
        sources.append(('reference', reference, True))
    pairs, conflicts = [], set()
    for (left, a, published_a), (right, b, published_b) in combinations(sources, 2):
        overlap = min(len(a), len(b))
        row = next((n for n in range(1, overlap + 1) if a[n] != b[n]), None)
        matched = row - 1 if row else overlap
        if row:
            status = 'conflict'
            conflicts.add(row)
        elif not overlap:
            status = 'insufficient'
        else:
            status = 'complete' if published_a and published_b else 'prefix'
        pairs.append(dict(left=left, right=right, status=status, overlap_rows=overlap,
                          matching_rows=matched, matching_updates=min(UPDATES, matched),
                          first_conflict_row=row))
    # Several pairs can first diverge on the same row. Describe its values once.
    if report['first_conflict']:
        conflicts.discard(report['first_conflict']['row'])
    report['pairs'] = pairs
    report['later_conflicts'] = [conflict_at(row, traces, reference) for row in sorted(conflicts)]


def coverage(records, traces, matched):
    # Every validated trace starts at 1 and has no gaps. Each record contributes
    # once per update, regardless of its own restarts or an external reference.
    lengths = [record['observed_updates'] for record in records]
    ranges = []
    first = 1
    for last in sorted(set(lengths) - {0}):
        ranges.append(dict(first=first, last=last,
                           records=[i for i, length in enumerate(lengths, 1) if length >= last]))
        first = last + 1
    common = min(min(lengths), matched)
    prefix = b''.join(traces[0][n] + b'\n' for n in range(1, common + 1))
    return dict(total_updates=UPDATES, covered_updates=max(lengths),
                common_prefix_updates=common, common_prefix_sha256=sha256(prefix).hexdigest(),
                cross_checked_updates=min(sorted(lengths)[-2], matched), ranges=ranges)


def compare(paths, reference=None, *, require_complete=False, pairs=False):
    if len(paths) < 2:
        raise ValueError('at least two distinct review bundles are required')
    records, traces, indices = [], [], {}
    for index, path in enumerate(paths, 1):
        try:
            report, trace, interruption = verified_bundle(path)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f'record {index}: {exc}') from exc
        digest = report['bundle_sha256']
        if digest in indices:
            raise ValueError(f'duplicate bundle in records {indices[digest]} and {index}')
        indices[digest] = index
        records.append(dict(index=index, bundle_sha256=digest, status=report['status'],
                            attempts=len(report['attempts']), interruption=interruption, observed_rows=len(trace),
                            observed_updates=report['observed_updates'], resume_at=report['resume_at'],
                            replayed_updates=report['replayed_updates'], trace_sha256=report['trace_sha256']))
        traces.append(trace)

    ref = {}
    ref_digest = read_reference(reference, ref) if reference is not None else None
    conflict = first_conflict(traces, ref)
    # Never claim agreement beyond a discrepancy, even if later rows match.
    matched = conflict['row'] - 1 if conflict else max(map(len, traces))
    comparison = dict(sha256=ref_digest, matching_rows=matched) if ref_digest else None
    counts = coverage(records, traces, matched)
    complete = sum(r['status'] == 'complete' for r in records)
    status = 'complete' if complete == len(records) else 'partial'
    result = dict(status=status, trace_only=True, records=records, complete_records=complete,
                  coverage=counts, reference=comparison, first_conflict=conflict)
    if pairs:
        add_pairs(result, traces, ref)
    if conflict:
        detail = f"{conflict['kind']} (trace row {conflict['row']})"
        result.update(status='conflict', error=f'first disagreement at {detail}')
    elif not counts['common_prefix_updates']:
        result.update(status='insufficient', error='no update shared by all records')
    elif require_complete and status != 'complete':
        result['error'] = 'every record must be complete'
    return result


def print_report(result):
    if 'records' not in result:
        return
    print(f"status={result['status']} complete_records={result['complete_records']}/{len(result['records'])}"
          " trace_only=true")
    for record in result['records']:
        fields = ('status', 'attempts', 'interruption', 'observed_updates', 'resume_at', 'replayed_updates')
        print(f"record={record['index']}", *(f'{k}={record[k]}' for k in fields if record[k] is not None))
        print(f"  bundle_sha256={record['bundle_sha256']}")
        if record['trace_sha256']:
            print(f"  trace_sha256={record['trace_sha256']}")
    counts = result['coverage']
    print(f"covered_updates={counts['covered_updates']}/{counts['total_updates']} "
          f"common_prefix_updates={counts['common_prefix_updates']} "
          f"cross_checked_updates={counts['cross_checked_updates']}")
    print(f"common_prefix_sha256={counts['common_prefix_sha256']}")
    for span in counts['ranges']:
        print(f"updates={span['first']}-{span['last']} records={span['records']}")
    if result['reference']:
        ref = result['reference']
        print(f"reference_matching_rows={ref['matching_rows']} reference_sha256={ref['sha256']}")
    for pair in result.get('pairs', []):
        row = pair['first_conflict_row']
        suffix = f' first_conflict_row={row}' if row else ''
        print(f"pair={pair['left']},{pair['right']} status={pair['status']} "
              f"matching_rows={pair['matching_rows']}/{pair['overlap_rows']} "
              f"matching_updates={pair['matching_updates']}{suffix}")
    if result['first_conflict']:
        for i, conflict in enumerate([result['first_conflict'], *result.get('later_conflicts', [])]):
            label = 'first_conflict' if i == 0 else 'pair_conflict'
            print(f"{label}={conflict['kind']} row={conflict['row']} baseline_group={conflict['baseline_group']}")
            for j, group in enumerate(conflict['groups']):
                print(f"group={j + 1} records={group['records']} reference={group['reference']} "
                      f"line_sha256={group['line_sha256']}")
                for field in conflict['fields']:
                    delta = field['deltas']
                    suffix = '' if delta is None else f" delta={delta[j] or 'unavailable'}"
                    print(f"  {field['name']}={field['values'][j]}{suffix}")
    print('Coverage counts distinct bundle contents. They can share a training run.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundles', type=Path, nargs='+', metavar='FILE', help='two or more review bundles')
    parser.add_argument('--reference', type=Path, metavar='TRACE', help='also compare with a complete log')
    parser.add_argument('--require-complete', action='store_true', help='require every bundle to be complete')
    parser.add_argument('--pairs', action='store_true',
                        help='separately compare every pair of records, including the reference if supplied')
    parser.add_argument('--json', action='store_true', help='write machine-readable output')
    args = parser.parse_args()
    try:
        result = compare(args.bundles, args.reference, require_complete=args.require_complete, pairs=args.pairs)
    except (OSError, RuntimeError, ValueError) as exc:
        result = dict(status='invalid', error=str(exc))
    result['ok'] = 'error' not in result
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print_report(result)
        if not result['ok']:
            print(f"Ape-X comparison failed: {result['error']}", file=sys.stderr)
    return int(not result['ok'])


if __name__ == '__main__':
    sys.exit(main())
