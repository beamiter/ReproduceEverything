"""Export validated policy-recovery results to a standalone offline dashboard."""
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
    subprocess.run([sys.executable, str(Path(__file__).with_name('check_gridworld_refresh.py')),
                    str(directory)], check=True)
    source = directory / 'results.csv'
    opener = open
    if not source.is_file():
        source = directory / 'results.csv.gz'
        opener = gzip.open
    integer_columns = {'seed', 'updates', 'shortest', 'successes', 'traps', 'cutoff',
                       'exit_action', 'exit_draws', 'exit_age', 'max_age',
                       'forced_batches', 'forced_exit'}
    strings = {'arm', 'trace_sha256', 'actions'}
    with opener(source, 'rt', newline='', encoding='utf-8') as stream:
        rows = [{key: int(value) if key in integer_columns else value if key in strings else float(value)
                 for key, value in row.items()} for row in csv.DictReader(stream)]
    packed = json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    template = Path(__file__).with_name('gridworld_refresh.html').read_text()
    token = '__GRIDWORLD_REFRESH_DATA__'
    if template.count(token) != 1:
        raise ValueError('Expected one data placeholder')
    with output.open('x', encoding='utf-8') as stream:
        stream.write(template.replace(token, packed))
    print(output)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: python3 examples/export_gridworld_refresh.py DIR OUT.html')
    export(*sys.argv[1:])
