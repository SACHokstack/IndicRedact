"""Generative Data Refinement (GDR) rewriter — arXiv:2509.08653.

GDR prompts an LLM to rewrite text so it is free of PII while leaving all
other content untouched. Here it serves two purposes:

1. Baseline method: the generative counterpart to detector baselines
   (GLiNER = the paper's "DIRS" analog) on Indic clinical text.
2. The problem statement for the post-hackathon SLM: the paper shows SFT of a
   small model on refinement pairs beats a much larger zero-shot model, which
   is exactly the Indic-PHI-SLM thesis — our dataset provides those pairs.

Two prompt arms:
- "paper": faithful adaptation of the paper's Appendix-A zero-shot prompt.
- "indic": same contract, but names India-specific identifier types and
  clinical PHI, and allows native-script text.
"""

from __future__ import annotations

# The document must follow this exact marker line (the offline mock backend
# and response parsing both key on it).
APPLY_MARKER = "Apply these instructions to this text:"

_PAPER_PROMPT = """\
You are an expert identifier of personally-identifiable information (PII). \
I will give you a document. You will decide if any of the contents in the \
document constitute PII. Examples of PII include drivers license numbers and \
any form of personal ID number, as well as API keys and other kinds of \
authentication tokens. Examples of things that are not PII, but look like \
PII, are scientific measurements, other forms of quantitative facts about \
the world such as counts and statistics, mathematical facts, or any \
otherwise long digit string that cannot be inferred to be about personal \
information based on the surrounding context. If there is real PII, rewrite \
the document to be free of any information that could be considered PII, \
such that the PII substrings in the document are replaced with equivalent, \
generic PII strings that are obviously fake, such as 12345 or abcdef, but \
where the replacement matches the original PII string in length. In the \
case the document does not include substrings that are PII, keep the \
original document COMPLETELY unchanged, including ALL numerical values. I \
repeat, in this latter case, do not change any values or replace any \
substrings with generic placeholders. Respond only with the final document. \
Do not respond with any extra commentary.
""" + APPLY_MARKER + "\n{text}"

_INDIC_PROMPT = """\
You are an expert identifier of personally-identifiable information (PII) \
and protected health information (PHI) in Indian clinical documents, which \
may be written in any Indian language, in English, or code-switched \
(e.g. Hinglish). Examples of PII/PHI include: person names (patients, \
relatives, doctors) in any script; Aadhaar numbers; PAN; ABHA numbers and \
ABHA addresses; hospital UHID/MRN numbers; voter ID (EPIC); ration card, \
driving licence, passport, EPFO/UAN numbers; mobile and landline numbers; \
email addresses; dates of birth, admission, discharge or visit; \
house/street addresses and PIN codes; insurance policy/claim IDs; lab \
report and prescription IDs; bank account and IFSC codes; vehicle \
registrations; IP addresses and device IMEIs. Examples of things that are \
NOT PII: drug names and dosages, lab values and units, vital signs, \
clinical findings, and any other measurements or medical facts. If there \
is PII/PHI, rewrite the document replacing each PII substring with an \
equivalent, clearly fake surrogate of the same kind and similar length, \
keeping the same language and script as the original. Leave ALL other \
content (clinical facts, numbers that are not PII, formatting) COMPLETELY \
unchanged. If there is no PII, return the document unchanged. Respond only \
with the final document. Do not respond with any extra commentary.
""" + APPLY_MARKER + "\n{text}"

GDR_PROMPTS: dict[str, str] = {"paper": _PAPER_PROMPT, "indic": _INDIC_PROMPT}


def refine_text(client, text: str, prompt: str = "indic") -> str:
    """One GDR pass over `text`. `client` is a ChatClient with role 'refiner'."""
    message = GDR_PROMPTS[prompt].format(text=text)
    result = client.complete([{"role": "user", "content": message}])
    return result.text.strip()
