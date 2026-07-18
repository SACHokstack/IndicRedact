from .nemotron import sample_nemotron_personas
from .sampler import available_languages, sample_persona, sample_personas, wordlist


def get_personas(language: str, script: str, n: int, seed: int,
                 source: str = "wordlist"):
    """persona_source 'wordlist' (default sampler) or 'nemotron'
    (Census-grounded Nemotron-Personas-India rows, cached locally)."""
    if source == "nemotron":
        return sample_nemotron_personas(language, script, n, seed)
    return sample_personas(language, script, n, seed)


__all__ = ["available_languages", "get_personas", "sample_persona",
           "sample_personas", "sample_nemotron_personas", "wordlist"]
