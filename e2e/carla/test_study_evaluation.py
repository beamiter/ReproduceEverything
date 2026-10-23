import unittest
from unittest.mock import patch
from study_policy_sidecar import StudyPolicyEnvironment
from ready_policy_sidecar import ReadyPolicyEnvironment
from center_study_evaluation import choose_arm


class StudyEvaluationTests(unittest.TestCase):
    def test_only_explicit_supported_reset_allocations(self):
        with patch.object(ReadyPolicyEnvironment,'__init__',return_value=None):
            for count in (6,36,72):self.assertEqual(StudyPolicyEnvironment(None,None,dict(study_max_resets=count),'/tmp').MAX_RESETS,count)
            for count in (None,0,7,73):
                with self.assertRaises(ValueError):StudyPolicyEnvironment(None,None,dict(study_max_resets=count),'/tmp')
        self.assertEqual(ReadyPolicyEnvironment.MAX_RESETS,24)

    def test_predefined_selection_never_promotes_failed_candidates(self):
        self.assertIsNone(choose_arm(dict(accepted=False),dict(accepted=False)))
        self.assertEqual(choose_arm(dict(accepted=True),dict(accepted=False)),'control')
        self.assertEqual(choose_arm(dict(accepted=False),dict(accepted=True)),'fresh')
        self.assertEqual(choose_arm(dict(accepted=True),dict(accepted=True)),'fresh')


if __name__=='__main__':unittest.main()
