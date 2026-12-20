# Click by Click — NeMo Speech: transcribe locally on your own GPU

Companion repository of the video **“NeMo Speech and Parakeet: transcribe a meeting locally, on your GPU”**, module 2
of the *Click by Click* course on the [NVIDIA NeMo](https://github.com/NVIDIA-NeMo) family. It covers
[NeMo Speech](https://github.com/NVIDIA-NeMo/Speech) (open source, Apache 2.0 license) and the
[Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) speech recognition model (CC BY 4.0).

Video (French; English and German versions coming): https://youtu.be/J36Kl_5g4AI

What you get at the end:

- NeMo Speech **3.1.0** (`nemo-toolkit`, speech recognition part) installed in a Python virtual environment, with
  the PyTorch build that matches a CUDA 13 driver;
- a script (`transcribe.py`) that transcribes one or more recordings **on your GPU**, with punctuation and
  capitalization, writes the text and **SRT subtitles**, and prints the duration and the peak GPU memory;
- a script (`wer.py`) that measures the **word error rate** against the text that was read, with
  [jiwer](https://github.com/jitsi/jiwer), and prints the differences;
- proof that nothing leaves the machine (a run inside a network namespace with no network at all);
- a script (`long_audio.py`) that switches the model to **local attention** to transcribe half an hour of audio in one
  go on an 8 GB laptop GPU.

The files are those of the English video: an English meeting between Emma Clarke (human resources) and Daniel Brooks
(sales), and two excerpts in French and German. The French and German videos run the same scripts, translated, on a
translated version of the same meeting (French: `transcrire.py`, `longs.py`, `reunion-rh.wav`; German:
`transkribieren.py`, `lang.py`, `besprechung-hr.wav`). The recordings are fictitious: a meeting written for the video
and played by two synthetic voices (no real person, no personal data).

## Repository layout

| Path | Content |
|---|---|
| `transcribe.py` | Load Parakeet (RAM first, then GPU), transcribe with timestamps, write `.txt` and `.srt`, print duration and peak GPU memory |
| `wer.py` | Word error rate: same normalization on both sides (lowercase, no punctuation, numbers spelled out, `15th` → `fifteenth`), `jiwer.process_words`, differences |
| `long_audio.py` | Same loading, local attention (256 frames on each side), one long file in one go |
| `make_long.sh` | Builds `audio/hr-meeting-long.wav`: the meeting repeated 12 times (29 min 46 s) |
| `audio/hr-meeting.wav` | The meeting of the video: 2 min 29 s, 16 kHz mono, two speakers |
| `audio/excerpt-fr.wav`, `audio/excerpt-de.wav` | Two short excerpts, in French and German |
| `reference.txt` | The text that was read for the meeting (one line per turn), reference of the error rate |
| `requirements.txt` | NeMo Speech pinned, with the `cu13` extra, and jiwer |
| `.env.example` | No key needed; optional offline switch and GPU choice |

## Prerequisites

- Linux or WSL 2 (the video uses Ubuntu 24.04 under WSL 2) with an **NVIDIA GPU** and a recent driver; the video uses
  an RTX 3070 Ti Laptop GPU with **8 GB**, driver 581.95 (CUDA 13). Under WSL 2, install nothing on the Linux side:
  the Windows driver exposes the GPU (`nvidia-smi` works in the distribution).
- Python 3.12 or later — the video uses [uv](https://docs.astral.sh/uv/) to create the environment.
- `ffmpeg` (for `ffprobe` and `make_long.sh`) and a **C compiler** (`sudo apt install build-essential`): Triton
  compiles a small module the first time the model runs ("Failed to find C compiler" otherwise).
- About 10 GB of disk space (PyTorch and its CUDA libraries, the 2.4 GB model).

## Walkthrough

### 1. Check the GPU, install

```bash
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv

git clone https://github.com/guilhembon/clic-par-clic-nemo-02-speech.git
cd clic-par-clic-nemo-02-speech
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "nemo-toolkit[asr,cu13]==3.1.0" jiwer --torch-backend cu132
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 2.12.0+cu132 True
```

**Pitfall:** without the `cu13` extra, `nemo-toolkit[asr]==3.1.0` pulls the latest PyTorch (2.16 at the time of the
video), which removed `torch.jit.script`: `import nemo.collections.asr` then fails. The `cu13` extra pins
`torch==2.12.0+cu132`, built for CUDA 13; `--torch-backend cu132` lets uv fetch it from the PyTorch index. With a
CUDA 12 driver, use the `cu12` extra (`torch==2.11.0+cu129`) and `--torch-backend cu129`.

### 2. Transcribe, subtitle

```bash
ffprobe -hide_banner audio/hr-meeting.wav 2>&1 | grep -E "Duration|Hz"
python transcribe.py audio/hr-meeting.wav     # first run: downloads the model (2.4 GB) into the Hugging Face cache
head -n 12 audio/hr-meeting.srt
```

What we measured on the 8 GB laptop GPU:

| Run | Result |
|---|---|
| Model on the GPU | 2.6 GB (loaded straight onto the GPU, it peaks at 5.1 GB while loading: two copies of the weights) |
| 2 min 29 s meeting, full attention | transcribed in about 5 s, peak 3.5 GB |
| 20 min or more, full attention | out of memory |
| 20 / 30 / 39 min, local attention | about 5.0 / 6.0 / 7.05 GB, in 10 / 13 / 16 s |

`transcribe()` resets NeMo's log level to “warning”; the filter on the `nemo_logger` logger keeps the screen clean
(Lhotse warnings, and “Full CUDA graph compilation failed … Falling back”, which we got under WSL 2 and which is
harmless).

On the first run, `huggingface_hub` also prints “You are sending unauthenticated requests to the HF Hub. Please
set a HF_TOKEN…”: the model is public, no token is needed; a token only raises the download rate limits.

### 3. Measure the quality

```bash
python wer.py reference.txt audio/hr-meeting.txt
```

On this meeting: **0.8 %** (3 errors out of 360 words: the city of Lyon heard as “Leone”, “team's” transcribed as
“team”, and an inserted “uh”), the same from one run to the next. The normalization matters: without it, punctuation,
case and “15th” versus “fifteenth” would count as errors. In the other videos, with the translated meeting: 1.6 % in
French (6 out of 387 words), 3.0 % in German (10 out of 333 words, mostly shortened forms such as “schreib” for
“schreibe”; the German `wer.py` also removes hyphens, so that “Online-Formular” equals “Onlineformular”). For a
language with elisions, such as French, split the apostrophes (`.replace("'", "' ")`); in English, keep them, or
“team's” counts as two words. Measure on your own recordings before relying on a figure.

### 4. Nothing leaves the machine; other languages

```bash
unshare -rn curl -sSI https://huggingface.co                                    # no network in this namespace
HF_HUB_OFFLINE=1 unshare -rn python transcribe.py audio/hr-meeting.wav         # same text, model read from the cache
python transcribe.py audio/excerpt-fr.wav audio/excerpt-de.wav                 # language detected automatically
```

`unshare -rn` needs unprivileged user namespaces (enabled on Ubuntu 24.04 under WSL 2); the GPU stays reachable
inside the namespace.

### 5. Long recordings: local attention

```bash
./make_long.sh                                              # audio/hr-meeting-long.wav, 29 min 46 s
python transcribe.py audio/hr-meeting-long.wav 2>&1 | tail -n 1   # RuntimeError: CUDA driver error: out of memory
python long_audio.py audio/hr-meeting-long.wav              # 584 segments, ~13 s, peak 6.0 GB
```

In full attention, every instant attends to every other one, and memory grows quickly with the duration. One line
switches the encoder to local attention: each frame (80 ms) only looks at 256 frames on each side, about twenty
seconds. The model card announces up to 24 minutes in full attention on an 80 GB A100, and up to three hours with local
attention; on an 8 GB GPU, count on about forty minutes at most, and split longer recordings.

## Going further

NeMo Speech also offers Canary models (transcription and translation), a streaming Nemotron ASR model, speech
synthesis models, and the tools to fine-tune a model on your own vocabulary (on a bigger GPU). The large Nemotron 3.5
Transcribe model (about 34 billion parameters) does not fit an 8 GB GPU.

## Course

- Previous: module 1, *Guardrails for your assistant with NeMo Guardrails*.
- Next: module 3, *Build a synthetic dataset with NeMo Data Designer*.

## License

MIT for the code of this repository (see `LICENSE`). The recordings in `audio/` and `reference.txt` were made for
the video (fictitious meeting, synthetic voices) and are shared under the same terms. NeMo Speech is distributed under
the Apache 2.0 license; the Parakeet TDT 0.6B v3 model under CC BY 4.0 (commercial use allowed, with attribution).
