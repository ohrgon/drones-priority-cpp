from pathlib import Path
import sys
import unittest
from unittest.mock import patch, call

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_validation as R


class CpuPriorityTests(unittest.TestCase):
    def test_first_phase_lowers_to_ten(self):
        with patch.object(R.os,'nice',side_effect=[0,10]) as nice:
            R.lower_cpu_priority()
        self.assertEqual(nice.call_args_list,[call(0),call(10)])

    def test_next_phase_does_not_cumulatively_lower_priority(self):
        for priority in (10,15,19):
            with self.subTest(priority=priority),patch.object(R.os,'nice',return_value=priority) as nice:
                R.lower_cpu_priority()
            nice.assert_called_once_with(0)
