"""The romanization step's settings: the languages, their official transliterations and the reference texts."""

from pydantic import BaseModel, ConfigDict


class Language(BaseModel):
    """A language FLORES-200 writes in one script and an official system writes in the other."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    flores: str  # the FLORES-200 file of the source text
    script: str  # the source text's script: Cyrillic or Latin
    versions: tuple[str, ...]  # official transliterations into the other script; the first is the main one
    web: str  # FineWeb-2's language code


LANGUAGES = {
    "uk": Language(flores="ukr_Cyrl", script="Cyrillic", versions=("KMU 55", "DSTU A", "DSTU B"), web="ukr"),
    "ru": Language(flores="rus_Cyrl", script="Cyrillic", versions=("ICAO 9303",), web="rus"),
    "be": Language(flores="bel_Cyrl", script="Cyrillic", versions=("National 2007",), web="bel"),
    "bg": Language(flores="bul_Cyrl", script="Cyrillic", versions=("Streamlined 2009",), web="bul"),
    "mk": Language(flores="mkd_Cyrl", script="Cyrillic", versions=("Official",), web="mkd"),
    "sr": Language(flores="srp_Cyrl", script="Cyrillic", versions=("Gaj Latin",), web="srp"),
    "kk": Language(flores="kaz_Cyrl", script="Cyrillic", versions=("Latin 2021",), web="kaz"),
    "az": Language(flores="azj_Latn", script="Latin", versions=("Cyrillic 1958",), web="azj"),
    "mo": Language(flores="ron_Latn", script="Latin", versions=("Cyrillic 1967", "Cyrillic 1967 max"), web="ron"),
}
SLAVIC = ("uk", "ru", "be", "bg", "mk", "sr")  # the Cyrillic Slavic languages, whose single-token coverage is measured
REFERENCES = ("eng_Latn", "hrv_Latn", "bos_Latn", "tur_Latn")  # tokenized as they are; English is the parity base
SPLITS = ("devtest", "dev")
BOOTSTRAP = 2000  # resamples of sentences, or of BrUK texts
FINEWEB2_REVISION = "af9c13333eb981300149d5ca60a8e9d659b276b9"
