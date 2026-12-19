import logging
import sys
import time
from pathlib import Path

import torch
import nemo.collections.asr as nemo_asr

# NeMo's log: errors only
logging.getLogger("nemo_logger").addFilter(lambda r: r.levelno >= logging.ERROR)

# The model: downloaded once, then read from the cache.
# Loaded in RAM, then copied to the GPU: no second copy on the GPU.
model = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3", map_location="cpu").cuda()
print(f"Model on the GPU: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

# Local attention: every instant only looks at 256 frames before it and 256 after it
model.change_attention_model(self_attention_model="rel_pos_local_attn", att_context_size=[256, 256])

# A single file, transcribed in one go
file = sys.argv[1]
start = time.perf_counter()
output = model.transcribe([file], timestamps=True, verbose=False)[0]
duration = time.perf_counter() - start

# The text, the number of segments, the duration and the memory
Path(file).with_suffix(".txt").write_text(output.text + "\n", encoding="utf-8")
segments = output.timestamp["segment"]
print(f"Segments: {len(segments)} · last one at {segments[-1]['end'] / 60:.1f} min")
print(f"Transcribed in {duration:.0f} s")
print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
