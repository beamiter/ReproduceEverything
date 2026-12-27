"""Build a standalone comparison of shortest-path budgets from a verified transfer archive."""
import argparse
import json
from pathlib import Path

from check_gridworld_scale import LAYOUTS, oracle, setup
from gridworld_budget import analyze, paired_budgets


def geometry(layout):
    h, w, trap, cells, _ = setup(layout)
    distances, _ = oracle(layout)
    # Flatten row by row for the browser. The saved action string uses Julia's column order.
    def index(cell):
        return (cell[0] - 1) * w + cell[1] - 1

    return dict(h=h, w=w, trap=index(trap), cells=list(map(index, cells)),
                dist=[distances.get((r, c)) for r in range(1, h + 1) for c in range(1, w + 1)])


def export(directory, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    records, cohorts = analyze(Path(directory))
    fields = ('layout', 'seed', 'alpha', 'schedule', 'updates', 'residual', 'actions',
              'successes', 'shortest', 'max_extra_steps', 'worst_row', 'worst_col',
              'evaluation', 'picks', 'fallback')
    data = dict(maps={layout: geometry(layout) for layout in LAYOUTS}, cohorts=cohorts,
                paired=paired_budgets(records),
                rows=[{key: row[key] for key in fields} for row in records if 9700 <= row['seed'] <= 9711])
    packed = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    template = Path(__file__).with_name('gridworld_budget.html').read_text(encoding='utf-8')
    token = '__GRIDWORLD_BUDGET_DATA__'
    if template.count(token) != 1:
        raise ValueError('Expected one data placeholder')
    with output.open('x', encoding='utf-8') as stream:
        stream.write(template.replace(token, packed))
    print(output.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    export(args.directory, args.output)
