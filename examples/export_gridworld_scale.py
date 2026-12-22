"""Build the offline cross-layout GridWorld dashboard after independent validation."""
import csv
import json
from pathlib import Path
import subprocess
import sys


def export(directory, output):
    directory = Path(directory).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    subprocess.run([sys.executable, str(Path(__file__).with_name('check_gridworld_scale.py')),
                    str(directory)], check=True)
    integers = {'seed', 'updates', 'shortest', 'successes', 'traps', 'cutoff'}
    strings = {'layout', 'schedule', 'trace_sha256', 'actions'}
    with (directory / 'summary.csv').open(newline='') as stream:
        rows = [{key: int(value) if key in integers else value if key in strings else float(value)
                 for key, value in row.items()} for row in csv.DictReader(stream)]
    rows = [row for row in rows if 9616 <= row['seed'] <= 9627]
    packed = json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    template = Path(__file__).with_name('gridworld_scale.html').read_text()
    token = '__GRIDWORLD_SCALE_DATA__'
    if template.count(token) != 1:
        raise ValueError('Expected one data placeholder')
    with output.open('x', encoding='utf-8') as stream:
        stream.write(template.replace(token, packed))
    print(output)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: python3 examples/export_gridworld_scale.py DIR OUT.html')
    export(*sys.argv[1:])
