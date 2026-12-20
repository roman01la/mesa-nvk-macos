# SPDX-License-Identifier: MIT
import unittest

from nvk_gpu_timing import coverage, parse, summarize


class CaptureTests(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(coverage([(8, 10), (1, 6), (3, 7), (2, 4)]), (9, 8))

    def test_delayed(self):
        rows, passes = summarize(parse([
            'other stderr\n',
            'NVK_TS\t8\t1\tsubmit\t2\t0\t0',
            'NVK_TS\t8\t1\tpresent\t0\t100',
            'NVK_TS\t8\t2\tpresent\t0\t125',
            'NVK_TS\t8\t1\tcb\t2\t1.0\t0\t30\t60\t0\t0',
            'NVK_TS\t8\t1\tpass\t1\t0\tcompute\t2\t2\t1\t11\t38\tshade',
            'NVK_TS\t8\t1\tcb\t1\t0.0\t0\t10\t40\t1\t0',
        ]))
        self.assertEqual(rows[0], (8, 1, 'ok', 2, 2, 0, 1, 50, 50, None, 10, 60, 100))
        self.assertEqual(rows[1][9], 25)
        self.assertEqual(passes[0][-3:], (27, 'shade', 'ok'))

    def test_missing_or_failed(self):
        rows, passes = summarize(parse([
            'NVK_TS\t8\t1\tsubmit\t3\t1\t0',
            'NVK_TS\t8\t1\tcb\t1\t0.0\t1\t50\t99\t1\t0',
            'NVK_TS\t8\t1\tcb\t2\t0.1\t0\t50\t15\t0\t0',
        ]))
        self.assertEqual(rows[0][7], None)
        self.assertEqual(set(rows[0][2].split('+')), {
            'bad-buffer', 'pass-count', 'buffer-count', 'no-data',
            'skipped-buffer', 'no-present'})
        self.assertFalse(passes)

    def test_reversed_or_outside_pass(self):
        rows, passes = summarize(parse([
            'NVK_TS\t3\t1\tsubmit\t1\t0\t0',
            'NVK_TS\t3\t1\tpresent\t0\t100',
            'NVK_TS\t3\t1\tcb\t1\t0.0\t0\t1\t11\t2\t1',
            'NVK_TS\t3\t1\tpass\t1\t0\trays\t1\t2\t3\t4\t3\t',
            'NVK_TS\t3\t1\tpass\t1\t1\trender\t1\t2\t3\t2\t12\t',
        ]))
        self.assertEqual(rows[0][2], 'bad-pass+pass-limit')
        self.assertFalse(passes)

    def test_malformed(self):
        for lines in (['NVK_TS\t1\t1\tcb\t2'], ['empty stderr']):
            with self.assertRaises(ValueError):
                parse(lines)


if __name__ == '__main__':
    unittest.main()
