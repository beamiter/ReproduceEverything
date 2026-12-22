"""Raw shard corruption, prefix selection and compact transfer archive regression."""
import csv
import gzip
import itertools
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check_gridworld_scale import POLICY, SUMMARY, oracle, rollout, setup
from check_gridworld_transfer import merge, validate

ROOT = Path(__file__).resolve().parents[1]


class RawTransferTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows, self.policies, self.keys = [], [], set()
        layout = '4x4-gate'
        cells = setup(layout)[3]
        _, values = oracle(layout)
        actions = ''.join(str(values[c].index(max(values[c]))+1) for c in cells)
        counts = rollout(layout,actions)
        for schedule in ('constant','step'):
            for update in (600,700):
                key = layout,9700,'0.0',schedule,update
                self.keys.add(key)
                identity = dict(zip(SUMMARY[:5],key))
                self.rows.append(dict(identity,**counts,q_mae=0.,q_max_error=0.,trace_sha256='a'*64,actions=actions))
                for i,cell in enumerate(cells):
                    self.policies.append(dict(identity,row=cell[0],col=cell[1],action=int(actions[i]),
                                              **dict(zip(POLICY[8:12],values[cell])),
                                              **dict(zip(POLICY[12:],[16*update if i==0 else 0,0,0,0]))))
        self.context = patch('check_gridworld_transfer.coverage',return_value=self.keys)
        self.context.start()
        self.addCleanup(self.context.stop)

    def write(self,name,summary=None,policy=None):
        directory = self.root/name
        directory.mkdir()
        for filename,fields,rows in (('summary.csv',SUMMARY,self.rows if summary is None else summary),
                                     ('policy.csv',POLICY,self.policies if policy is None else policy)):
            with (directory/filename).open('w',newline='') as file:
                writer = csv.DictWriter(file,fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        return directory

    def reject(self,message):
        with self.assertRaisesRegex(ValueError,message):
            validate(self.write('raw'))

    def test_complete_and_merge(self):
        self.assertEqual(validate(self.write('whole')),(4,56))
        a = self.write('a',self.rows[:2],self.policies[:28])
        b = self.write('b',self.rows[2:],self.policies[28:])
        self.assertEqual(merge([b,a],self.root/'merged'),(4,56))
        self.assertEqual(validate(self.root/'merged'),(4,56))

    def test_merge_duplicate_rejected_without_publish(self):
        a = self.write('a')
        out = self.root/'out'
        with self.assertRaisesRegex(ValueError,'distinct'):
            merge([a,a],out)
        self.assertFalse(out.exists())
        b = self.write('b')
        with self.assertRaisesRegex(ValueError,'duplicate summary'):
            merge([a,b],out)
        self.assertFalse(out.exists())

    def test_missing_summary(self):
        self.rows.pop()
        self.reject('Cartesian coverage')

    def test_missing_policy_cell(self):
        self.policies.pop()
        self.reject('missing cells')

    def test_duplicate_policy_cell(self):
        self.policies.insert(1,self.policies[0].copy())
        self.reject('duplicate cell')

    def test_first_argmax_tie(self):
        self.policies[0].update(q_up=2.,q_down=2.,action=2)
        self.reject('first argmax')

    def test_nonfinite_q(self):
        self.policies[0]['q_up']='NaN'
        self.reject('finite')

    def test_q_error(self):
        self.rows[0]['q_mae']=.1
        self.rows[0]['q_max_error']=.1
        self.reject('Q mean error')

    def test_draw_total(self):
        self.policies[0]['n_up']+=1
        self.reject('draw total')

    def test_uniform_pairing(self):
        # Last checkpoint of step schedule, after prefixes have diverged.
        self.policies[42]['n_up']-=1
        self.policies[42]['n_down']+=1
        self.reject('uniform draws')

    def test_prefix_trace(self):
        self.rows[2]['trace_sha256']='b'*64
        self.reject('paired summary prefix')

    def test_checkpoint_order(self):
        self.policies = self.policies[14:28]+self.policies[:14]+self.policies[28:]
        self.reject('cumulative draw order')


class SelectorTests(unittest.TestCase):
    def test_cycle_safety(self):
        from gridworld_transfer import cycle_safe
        layout = '4x4-gate'
        cells = setup(layout)[3]
        _,q = oracle(layout)
        actions = ''.join(str(q[c].index(max(q[c]))+1) for c in cells)
        self.assertTrue(cycle_safe(layout,actions))
        self.assertFalse(cycle_safe(layout,'1'*len(cells)))
        # Explicitly choose a trap-entering transition in an otherwise safe policy.
        trap = setup(layout)[2]
        from check_gridworld_scale import neighbor
        for i,cell in enumerate(cells):
            for a in range(1,5):
                if neighbor(cell,a,4,4)==trap:
                    unsafe = actions[:i]+str(a)+actions[i+1:]
                    self.assertFalse(cycle_safe(layout,unsafe))
                    return
        self.fail('fixture has no transition into trap')

    def test_prefix_selection_ties_and_fallback(self):
        from gridworld_transfer import Prefix
        selector = Prefix()
        first = selector.choose(600,.5,False,False)
        self.assertEqual(first,dict(frozen=600,residual_pick=600,ascent_pick=600,graph_pick=600))
        second = selector.choose(700,.4,False,False)
        self.assertEqual(second,dict(frozen=600,residual_pick=700,ascent_pick=700,graph_pick=700))
        third = selector.choose(800,.6,False,True)
        self.assertEqual(third,dict(frozen=600,residual_pick=700,ascent_pick=800,graph_pick=800))
        fourth = selector.choose(900,.6,True,True)
        self.assertEqual(fourth,dict(frozen=600,residual_pick=700,ascent_pick=900,graph_pick=800))
        fifth = selector.choose(1000,.4,True,True)
        self.assertEqual(fifth,dict(frozen=600,residual_pick=700,ascent_pick=1000,graph_pick=1000))
        self.assertEqual(selector.choose(1100,.4,True,True),fifth)

    def test_invalid_prefix_inputs(self):
        from gridworld_transfer import Prefix
        for residual in (float('nan'),float('inf'),-.1):
            with self.subTest(residual=residual), self.assertRaises((ValueError,AssertionError)):
                Prefix().choose(600,residual,False,False)
        with self.assertRaises((ValueError,AssertionError)):
            Prefix().choose(600,.1,True,False)
        for next_step in (600,500):
            selector = Prefix()
            selector.choose(600,.1,False,False)
            with self.assertRaises((ValueError,AssertionError)):
                selector.choose(next_step,.1,False,False)

    def test_full_compact_archive(self):
        from gridworld_transfer import verify
        cohorts = verify(ROOT/'evidence/gridworld-transfer',reference=ROOT/'evidence/gridworld-refresh/guard.csv.gz')
        self.assertEqual(len(cohorts),120)

    def test_independent_prefix_search(self):
        # Brute force over past snapshots. For graph eligibility use the
        # independent rollout count instead of the streaming graph walk.
        with gzip.open(ROOT/'evidence/gridworld-transfer/records.csv.gz','rt',newline='') as file:
            reader = csv.DictReader(file)
            def trial(row):
                return tuple(row[k] for k in ('layout','seed','alpha','schedule'))
            for _,group in itertools.groupby(reader,trial):
                past = []
                for row in group:
                    past.append(row)
                    for name, test in (
                        ('residual_pick', lambda r: True),
                        ('ascent_pick', lambda r: int(r['violations'])==0),
                        ('graph_pick', lambda r: int(r['successes'])==len(r['actions']))):
                        winner = min(filter(test,past),key=lambda r:float(r['residual']),default=row)
                        self.assertEqual(winner['updates'],row[name])

    def test_reject_tampering_before_scoring(self):
        from gridworld_transfer import verify
        with TemporaryDirectory() as tmp:
            archive = Path(tmp)/'study'
            shutil.copytree(ROOT/'evidence/gridworld-transfer',archive)
            path = archive/'records.csv.gz'
            with gzip.open(path,'rt',newline='') as file:
                reader = csv.DictReader(file)
                rows = list(reader)
            rows[0]['graph_pick'] = rows[1]['updates']
            with gzip.open(path,'wt',newline='') as file:
                writer = csv.DictWriter(file,fieldnames=reader.fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError,'selection differs'):
                verify(archive)


if __name__=='__main__':
    unittest.main()
