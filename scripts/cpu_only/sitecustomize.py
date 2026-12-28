"""Used only by `run_main.py --smoke`. Python loads this file by itself when its folder is on PYTHONPATH.

The official code always calls `inputs.to("cuda")` (rewardbench/models/pipeline.py), so it stops on a machine without a
GPU. Here that one call goes to the CPU instead. The official files are not changed, and the main run never loads this.
"""
try:
    import torch
    from transformers import BatchEncoding
except ImportError:
    pass
else:
    if not torch.cuda.is_available():
        original = BatchEncoding.to

        def to_cpu(self, device, **kwargs):
            return original(self, "cpu" if str(device).startswith("cuda") else device, **kwargs)

        BatchEncoding.to = to_cpu
