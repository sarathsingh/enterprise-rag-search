"""Who may read what. The company, its staff and these rules are fictional."""

from dataclasses import dataclass

from .data import Document, documents

BANKS = {
    "bank_of_america_2024": "coverage-bofa",
    "citigroup_2024": "coverage-citi",
    "jpmorgan_chase_2024": "coverage-jpm",
    "morgan_stanley_2024": "coverage-ms",
}


@dataclass(frozen=True)
class User:
    name: str
    role: str
    groups: tuple[str, ...]


# Analysts who cover rival banks must not see each other's files, even within one department.
USERS = {
    "tara": User("Tara", "Maintenance technician", ("maintenance",)),
    "harish": User("Harish", "HR partner", ("hr",)),
    "bella": User("Bella", "Analyst, Bank of America", ("coverage-bofa",)),
    "chen": User("Chen", "Analyst, Citigroup", ("coverage-citi",)),
    "jaya": User("Jaya", "Analyst, JPMorgan Chase", ("coverage-jpm",)),
    "miguel": User("Miguel", "Analyst, Morgan Stanley", ("coverage-ms",)),
    "rina": User("Rina", "Head of research", tuple(BANKS.values())),
    "newjoiner": User("Noor", "New joiner, no access yet", ()),
}


def readers(document: Document) -> list[str]:
    return [BANKS.get(document.id, document.group)]


def everyone_allowed() -> dict[str, list[str]]:
    return {document.id: readers(document) for document in documents()}
