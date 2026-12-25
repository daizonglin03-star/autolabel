"""An interrupted Locate pass must retain completed batches for restart."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import auto_annotate_3sku_pose_add_locateanything3b_sam as base


class FakeWorker:
    def __init__(self, *args, **kwargs):
        self.cuda_batch = SimpleNamespace(limit=None, oom_retries=0)


class LocateResumeTests(unittest.TestCase):
    def test_restart_reuses_primary_batches_and_invalidates_changed_image(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'cache').mkdir()
            (root/'locate_debug').mkdir()
            config = root/'locate.yaml'
            config.write_text('model: fake')
            paths = [root/f'image-{i}.png' for i in range(4)]
            for path in paths:
                path.write_bytes(b'fake')
            frames = {str(p): np.full((10, 10, 3), i+1, np.uint8)
                      for i, p in enumerate(paths)}
            args = SimpleNamespace(reuse_locate_cache=True, locate_checkpoint='fake',
                locate_config=str(config), locate_max_new_tokens=32,
                xany_server_root='fake', batch_size=2)
            classes = [dict(label='lays_classic', prompt='yellow chips bag')]
            raw = dict(classes=classes)
            calls = []
            interrupt = True

            def detect(worker, batch, classes):
                indices = [int(frame[0, 0, 0]) for frame in batch]
                calls.append(indices)
                if interrupt and indices[0] == 3:
                    raise RuntimeError('simulated interruption')
                return [[dict(label='lays_classic', x1=1, y1=1, x2=8, y2=9)]
                        for _ in batch]

            with patch.object(base, 'load_locate_worker', return_value=FakeWorker), \
                 patch.object(base, 'release_locate_worker'), \
                 patch.object(base.shared, 'locate_multiclass_batch', side_effect=detect), \
                 patch.object(base.shared, '_color_fallback_detections', return_value=[]), \
                 patch.object(base.shared, 'draw_locate_debug', return_value=frames[str(paths[0])]):
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    base.run_locate(args, paths, frames, classes, raw, root)
                primary = json.loads((root/'cache/locate_primary_results.json').read_text())
                self.assertEqual(set(primary['images']), set(map(str, paths[:2])))
                self.assertFalse((root/'cache/locate_results.json').exists())

                interrupt = False
                calls.clear()
                result = base.run_locate(args, paths, frames, classes, raw, root)
                self.assertEqual(calls, [[3, 4]])
                self.assertEqual(set(result), set(map(str, paths)))

                paths[0].write_bytes(b'changed source image')
                calls.clear()
                result = base.run_locate(args, paths, frames, classes, raw, root)
                self.assertEqual(calls, [[1]])
                self.assertEqual(len(result), 4)


if __name__ == '__main__':
    unittest.main()
