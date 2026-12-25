"""Failure-path checks without allocating GPU memory or reading extra images."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_obb_pipeline.cuda_batch import AdaptiveCudaBatch


class AdaptiveCudaBatchTests(unittest.TestCase):
    def test_backoff_keeps_order_and_limit_across_calls(self):
        runner = AdaptiveCudaBatch()
        calls = []

        def generate(rows, *, temperature):
            self.assertEqual(temperature, 0)
            calls.append(list(rows))
            if len(rows) > 2:
                raise torch.OutOfMemoryError('simulated CUDA allocation failure')
            return [f'answer-{row}' for row in rows]

        with patch('video_obb_pipeline.cuda_batch._release_cuda_memory') as cleanup:
            self.assertEqual(runner.run(list(range(9)), generate, temperature=0),
                             [f'answer-{i}' for i in range(9)])
            self.assertEqual(cleanup.call_count, 2)
            calls.clear()
            self.assertEqual(runner.run([9, 10, 11], generate, temperature=0),
                             ['answer-9', 'answer-10', 'answer-11'])
            self.assertEqual(calls, [[9, 10], [11]])
        self.assertEqual(runner.limit, 2)
        self.assertEqual(runner.oom_retries, 2)

    def test_later_failure_does_not_repeat_completed_items(self):
        runner = AdaptiveCudaBatch()
        runner.limit = 4
        calls = []

        def generate(rows):
            calls.append(list(rows))
            if rows[0] >= 4 and len(rows) > 2:
                raise torch.OutOfMemoryError('simulated harder batch')
            return rows

        with patch('video_obb_pipeline.cuda_batch._release_cuda_memory'):
            self.assertEqual(runner.run(list(range(8)), generate), list(range(8)))
        self.assertEqual(calls, [[0, 1, 2, 3], [4, 5, 6, 7], [4, 5], [6, 7]])

    def test_single_image_oom_propagates(self):
        def generate(rows):
            raise torch.OutOfMemoryError('single image still fails')

        with self.assertRaisesRegex(torch.OutOfMemoryError, 'single image still fails'):
            AdaptiveCudaBatch().run([0], generate)

    def test_unrelated_errors_propagate_without_retry(self):
        calls = []

        def generate(rows):
            calls.append(rows)
            raise ValueError('invalid model input')

        with self.assertRaisesRegex(ValueError, 'invalid model input'):
            AdaptiveCudaBatch().run([0, 1], generate)
        self.assertEqual(len(calls), 1)

    def test_incomplete_output_cannot_silently_drop_images(self):
        with self.assertRaisesRegex(RuntimeError, '1 answers for 2 images'):
            AdaptiveCudaBatch().run([0, 1], lambda rows: ['answer'])

    def test_empty_input_does_not_invoke_model(self):
        self.assertEqual(AdaptiveCudaBatch().run([], None), [])


if __name__ == '__main__':
    unittest.main()
