from .. import config
from .script_check import ScriptCheckResult, check_script
from . import sarvam

__all__ = ["ScriptCheckResult", "check_script", "sarvam", "generation_mode"]


def generation_mode(language: str) -> str:
    """Release caveat flag: tier-3 languages and languages Sarvam lang-ID
    cannot verify get "low_resource_unverified" (code-switched tier-4 is
    deliberately unverifiable and stays "standard")."""
    lang_cfg = config.languages()[language]
    if lang_cfg["tier"] == 4:
        return "standard"
    if lang_cfg["tier"] == 3 or language not in sarvam._SARVAM_CODES:
        return "low_resource_unverified"
    return "standard"
