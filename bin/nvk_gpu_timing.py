#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Report NVK_GPU_TIMING captures, including delayed and out-of-order results."""

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class Frame:
    expected: int = 0
    skipped: int = 0
    present: int = 0
    buffers: dict = field(default_factory=dict)
    passes: dict = field(default_factory=dict)
    issues: set = field(default_factory=set)


def parse(lines):
    frames = defaultdict(Frame)
    for n, line in enumerate(lines, 1):
        if not line.startswith('NVK_TS\t'):
            continue
        try:
            _, device, frame, event, *args = line.rstrip('\r\n').split('\t')
            f = frames[int(device), int(frame)]
            if event == 'submit':
                expected, skipped, status = map(int, args)
                f.expected += expected
                f.skipped += skipped
                if status:
                    f.issues.add('submit-error')
            elif event == 'present':
                status, when = map(int, args)
                if status not in (0, 1000001003):  # VK_SUCCESS or VK_SUBOPTIMAL_KHR
                    f.issues.add('present-error')
                if f.present:
                    f.issues.add('duplicate-present')
                f.present = when
            elif event == 'cb':
                serial, queue, status, start, stop, count, dropped = args
                key = int(serial)
                if key in f.buffers:
                    f.issues.add('duplicate-buffer')
                f.buffers[key] = (queue, int(status), int(start), int(stop),
                                  int(count), int(dropped))
            elif event == 'pass':
                serial, index, kind, x, y, z, start, stop, label = args
                key = (int(serial), int(index))
                if key in f.passes:
                    f.issues.add('duplicate-pass')
                f.passes[key] = (kind, int(x), int(y), int(z), int(start),
                                 int(stop), label)
            else:
                raise ValueError('unknown event')
        except ValueError as exc:
            raise ValueError(f'malformed NVK_TS event on line {n}') from exc
    if not frames:
        raise ValueError('no NVK_TS events found')
    return frames


def coverage(intervals):
    """Elapsed envelope and interval union. Never sum concurrent queues."""
    if not intervals:
        return 0, 0
    ordered = sorted(intervals)
    first = end = ordered[0][0]
    total = 0
    for a, b in ordered:
        total += max(0, b - max(a, end))
        end = max(end, b)
    return end - first, total


def summarize(frames):
    rows, passes = [], []
    for (device, frame), f in sorted(frames.items()):
        intervals, valid = [], []
        if f.skipped:
            f.issues.add('skipped-buffer')
        if f.expected != len(f.buffers):
            f.issues.add('buffer-count')
        if not f.present:
            f.issues.add('no-present')
        if len(f.passes) != sum(b[4] for b in f.buffers.values()):
            f.issues.add('pass-count')
        for serial, (_, status, a, b, _, dropped) in f.buffers.items():
            if dropped:
                f.issues.add('pass-limit')
            if status or not (0 < a <= b):
                f.issues.add('bad-buffer')
            else:
                intervals.append((a, b))
        for (serial, index), (kind, x, y, z, a, b, label) in f.passes.items():
            buffer = f.buffers.get(serial)
            if not buffer or buffer[1] or not (0 <= index < buffer[4]) or not (
                    0 < buffer[2] <= a <= b <= buffer[3]):
                f.issues.add('bad-pass')
                continue
            valid.append((device, frame, serial, index, buffer[0], kind,
                          x, y, z, a, b, b - a, label))
        if not intervals:
            f.issues.add('no-data')
        status = '+'.join(sorted(f.issues)) or 'ok'
        span, covered = coverage(intervals)
        previous = frames.get((device, frame - 1))
        cadence = None
        if previous and previous.present and f.present > previous.present:
            cadence = f.present - previous.present
        rows.append((device, frame, status, f.expected, len(intervals), f.skipped,
                     len(valid), span if intervals else None,
                     covered if intervals else None, cadence,
                     min((a for a, _ in intervals), default=None),
                     max((b for _, b in intervals), default=None),
                     f.present or None))
        passes.extend((*row, status) for row in valid)
    return rows, passes


def ms(value):
    return '' if value is None else f'{value / 1e6:.6f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=argparse.FileType('r', encoding='utf-8',
                                                     errors='replace'))
    parser.add_argument('--passes', action='store_true', help='report pass details')
    parser.add_argument('--frame', type=int)
    parser.add_argument('--top', type=int, help='longest N samples from complete frames')
    args = parser.parse_args()
    if args.top is not None and args.top < 1:
        parser.error('--top must be positive')
    try:
        rows, passes = summarize(parse(args.log))
    except ValueError as exc:
        parser.error(str(exc))
    out = csv.writer(sys.stdout, lineterminator='\n')
    selected = passes if args.passes else rows
    if args.frame is not None:
        selected = [r for r in selected if r[1] == args.frame]
    if args.top:
        status, duration = (-1, -3) if args.passes else (2, 7)
        selected = sorted((r for r in selected if r[status] == 'ok'),
                          key=lambda r: -r[duration])[:args.top]
    if args.passes:
        out.writerow('device frame command_buffer pass queue kind x y z start_ns '
                     'end_ns elapsed_ms label frame_status'.split())
        for row in selected:
            # Quoting alone does not prevent spreadsheet formula evaluation.
            label = row[-2]
            if label.lstrip().startswith(('=', '+', '-', '@')):
                label = "'" + label
            out.writerow((*row[:-3], ms(row[-3]), label, row[-1]))
    else:
        out.writerow('device frame status expected_buffers timed_buffers '
                     'skipped_buffers passes span_ms covered_ms '
                     'host_present_interval_ms start_ns end_ns host_present_ns'.split())
        for row in selected:
            out.writerow((*row[:7], *(ms(v) for v in row[7:10]), *row[10:]))
    if not selected:
        print('No matching samples. Check capture mode and frame status.',
              file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
