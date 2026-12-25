"""Retry CUDA batches at smaller sizes without dropping or reordering inputs."""

import gc

import torch


def _release_cuda_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class AdaptiveCudaBatch:
    """Remember an OOM ceiling across calls to the same loaded model."""

    def __init__(self):
        self.limit = None
        self.oom_retries = 0

    def run(self, requests, generate, **kwargs):
        outputs = []
        offset = 0
        while offset < len(requests):
            size = min(self.limit or len(requests), len(requests) - offset)
            part = requests[offset:offset + size]
            try:
                answers = generate(part, **kwargs)
            except torch.OutOfMemoryError:
                if size == 1:
                    # A single-image failure needs the original error/traceback.
                    raise
                self.limit = max(1, size // 2)
                self.oom_retries += 1
            else:
                if len(answers) != size:
                    raise RuntimeError(
                        f'LocateAnything returned {len(answers)} answers for {size} images'
                    )
                outputs.extend(answers)
                offset += size
                continue

            # Leave the except block first: its traceback can hold GPU tensors.
            _release_cuda_memory()
            print(f'[LOCATE-OOM] batch {size} -> {self.limit}; retrying the same '
                  'images, keeping this limit for subsequent batches', flush=True)
        return outputs
