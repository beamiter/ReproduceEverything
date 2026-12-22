"""Export independently verified checkpoint-selection results as an offline dashboard."""
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys


def export(directory, output):
    directory, output = Path(directory).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    subprocess.run([sys.executable, str(Path(__file__).with_name('gridworld_transfer.py')),
                    '--verify', str(directory)], check=True)
    integers = {'seed', 'updates', 'shortest', 'successes', 'traps', 'cutoff', 'violations',
                'cycle_safe', 'frozen', 'residual_pick', 'ascent_pick', 'graph_pick'}
    strings = {'layout', 'schedule', 'trace_sha256', 'actions'}
    with gzip.open(directory / 'records.csv.gz', 'rt', newline='', encoding='utf-8') as stream:
        rows = [{key: int(value) if key in integers else value if key in strings else float(value)
                 for key, value in row.items()} for row in csv.DictReader(stream)
                if 9700 <= int(row['seed']) <= 9711]
    packed = json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    template = Path(__file__).with_name('gridworld_transfer.html').read_text()
    token = '__GRIDWORLD_TRANSFER_DATA__'
    if template.count(token) != 1:
        raise ValueError('Expected one data placeholder')
    with output.open('x', encoding='utf-8') as stream:
        stream.write(template.replace(token, packed))
    print(output)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: python3 examples/export_gridworld_transfer.py DIR OUT.html')
    export(*sys.argv[1:])
