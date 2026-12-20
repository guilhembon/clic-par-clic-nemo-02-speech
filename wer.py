import re
import sys

import jiwer

# Numbers the model writes as digits, spelled out in the reference
NUMBERS = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "10": "ten", "15": "fifteen", "15th": "fifteenth", "20": "twenty", "30": "thirty"}


# Same spelling on both sides: lowercase, no punctuation
def normalize(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"\d+(?:st|nd|rd|th)?", lambda m: NUMBERS.get(m.group(), m.group()), text)
    text = re.sub(r"[^\w']+", " ", text)
    return " ".join(text.split())


reference = normalize(open(sys.argv[1], encoding="utf-8").read())
transcription = normalize(open(sys.argv[2], encoding="utf-8").read())

# The error rate: words substituted, deleted or inserted, over the number of expected words
result = jiwer.process_words(reference, transcription)
errors = result.substitutions + result.deletions + result.insertions
print(f"Word error rate: {result.wer:.1%}")
print(f"{errors} errors out of {len(reference.split())} words")

# The differences, one per line
for chunk in [c for c in result.alignments[0] if c.type != "equal"][:5]:
    expected = " ".join(result.references[0][chunk.ref_start_idx:chunk.ref_end_idx]) or "—"
    transcribed = " ".join(result.hypotheses[0][chunk.hyp_start_idx:chunk.hyp_end_idx]) or "—"
    print(f"  expected: {expected:<28} transcribed: {transcribed}")
