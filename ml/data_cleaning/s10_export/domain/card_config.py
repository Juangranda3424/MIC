"""User-owned fields of the dataset card (``config/<name>_card.json``), validated strictly.

License and consent live here and only here: they are not tracked per video
in the data (user decision). Any string containing ``TODO`` is a placeholder
the stage warns about on every run.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

TODO = "TODO"

_SOURCE_KEYS = ("name", "url_or_reference", "license", "notes")
_KEYS = ("title", "version", "sources", "consent", "intended_use", "out_of_scope_use",
         "authors", "contact", "anonymized", "known_limitations")


def _check_keys(data, where: str, keys: tuple) -> None:
    if not isinstance(data, Mapping):
        raise ValueError(f"{where}: expected an object, got {type(data).__name__}")
    unknown = sorted(set(data) - set(keys))
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}")
    missing = [key for key in keys if key not in data]
    if missing:
        raise ValueError(f"{where}: missing key(s) {missing}")


def _text(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field}: expected a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True)
class Source:
    """One data source with its license as published by its owners."""

    name: str
    url_or_reference: str
    license: str
    notes: str

    @classmethod
    def from_dict(cls, data, where: str) -> "Source":
        _check_keys(data, where, _SOURCE_KEYS)
        notes = data["notes"]
        if not isinstance(notes, str):
            raise ValueError(f"{where}.notes: expected a string, got {notes!r}")
        return cls(name=_text(data["name"], f"{where}.name"),
                   url_or_reference=_text(data["url_or_reference"], f"{where}.url_or_reference"),
                   license=_text(data["license"], f"{where}.license"), notes=notes)


@dataclass(frozen=True)
class CardConfig:
    """Validated card config (see ``s10_export/config/*.json``)."""

    title: str
    version: str
    sources: tuple[Source, ...]
    consent: str | None
    intended_use: str
    out_of_scope_use: str
    authors: str
    contact: str
    anonymized: bool
    known_limitations: tuple[str, ...]

    @classmethod
    def from_dict(cls, data) -> "CardConfig":
        """Validate a parsed card config.

        Raises:
            ValueError: unknown or missing keys, or a value of the wrong type.
        """
        _check_keys(data, "card config", _KEYS)
        sources = data["sources"]
        if not isinstance(sources, list) or not sources:
            raise ValueError(f"sources: expected a non-empty list, got {sources!r}")
        consent = data["consent"]
        if consent is not None:
            consent = _text(consent, "consent")
        anonymized = data["anonymized"]
        if not isinstance(anonymized, bool):
            raise ValueError(f"anonymized: expected true/false, got {anonymized!r}")
        limitations = data["known_limitations"]
        if not isinstance(limitations, list):
            raise ValueError(f"known_limitations: expected a list, got {limitations!r}")
        return cls(
            title=_text(data["title"], "title"),
            version=_text(data["version"], "version"),
            sources=tuple(Source.from_dict(s, f"sources[{i}]") for i, s in enumerate(sources)),
            consent=consent,
            intended_use=_text(data["intended_use"], "intended_use"),
            out_of_scope_use=_text(data["out_of_scope_use"], "out_of_scope_use"),
            authors=_text(data["authors"], "authors"),
            contact=_text(data["contact"], "contact"),
            anonymized=anonymized,
            known_limitations=tuple(_text(item, f"known_limitations[{i}]")
                                    for i, item in enumerate(limitations)),
        )

    def todo_fields(self) -> list[str]:
        """Return the field paths whose text still holds a ``TODO`` placeholder, in file order."""
        fields: list[tuple[str, str | None]] = [("title", self.title), ("version", self.version)]
        for i, source in enumerate(self.sources):
            fields += [(f"sources[{i}].{key}", getattr(source, key)) for key in _SOURCE_KEYS]
        fields += [("consent", self.consent), ("intended_use", self.intended_use),
                   ("out_of_scope_use", self.out_of_scope_use), ("authors", self.authors),
                   ("contact", self.contact)]
        fields += [(f"known_limitations[{i}]", item)
                   for i, item in enumerate(self.known_limitations)]
        return [name for name, value in fields if value is not None and TODO in value]
