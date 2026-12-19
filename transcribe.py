import logging
import sys
import textwrap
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

# The transcription, with the time of every word and every sentence
files = sys.argv[1:]
start = time.perf_counter()
outputs = model.transcribe(files, timestamps=True, verbose=False)
duration = time.perf_counter() - start


def timestamp(t):
    h, rest = divmod(t, 3600)
    m, s = divmod(rest, 60)
    return f"{int(h):02}:{int(m):02}:{s:06.3f}".replace(".", ",")


# The text, then the subtitles: one segment per sentence
for file, output in zip(files, outputs):
    base = Path(file).with_suffix("")
    base.with_suffix(".txt").write_text(output.text + "\n", encoding="utf-8")
    with open(base.with_suffix(".srt"), "w", encoding="utf-8") as srt:
        for i, seg in enumerate(output.timestamp["segment"], 1):
            srt.write(f"{i}\n{timestamp(seg['start'])} --> {timestamp(seg['end'])}\n{seg['segment']}\n\n")
    print(f"── {file}")
    print(textwrap.fill(textwrap.shorten(output.text, 330, placeholder=" …"), 100), "\n")

# The duration and the GPU memory
print(f"Transcribed in {duration:.1f} s")
print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
