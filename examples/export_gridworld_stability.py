"""Export the validated GridWorld replay comparison as an offline HTML file."""
import csv
import json
from pathlib import Path
import subprocess
import sys


def export(directory, output):
    directory, output = Path(directory).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    validator = Path(__file__).with_name('check_gridworld_stability.py')
    subprocess.run([sys.executable, str(validator), str(directory)], check=True)
    tables = {}
    integers = {'seed', 'updates', 'shortest', 'successes', 'traps', 'cutoff', 'row', 'col', 'action',
                'n_up', 'n_down', 'n_left', 'n_right'}
    for name in ('summary', 'policy'):
        with (directory / (name + '.csv')).open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        tables[name] = [{k: int(v) if k in integers else v if k in ('schedule', 'trace_sha256') else float(v)
                         for k, v in row.items()} for row in rows]
    data = json.dumps(tables, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    html = Path(__file__).with_name('gridworld_stability.html').read_text()
    token = '__GRIDWORLD_STABILITY_DATA__'
    if html.count(token) != 1:
        raise ValueError('Expected exactly one data placeholder')
    with output.open('x') as stream:
        stream.write(html.replace(token, data))
    print(output)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: python3 examples/export_gridworld_stability.py DIR OUT.html')
    export(*sys.argv[1:])
