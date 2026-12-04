"""Load the policy documents and cut them into passages.

A passage is one section of one document. Policies are written so that a
section answers one question, so the section is the natural unit. A fixed
window of characters would cut "15 days per year" away from "vacation".
"""
from dataclasses import dataclass
from pathlib import Path

import yaml

CORPUS = Path(__file__).resolve().parents[2] / "corpus"


@dataclass(frozen=True)
class Passage:
    doc_id: str
    title: str
    section: str
    audience: str   # "all", or the one role that may read it
    text: str

    @property
    def ref(self) -> str:
        return f"{self.doc_id}#{self.section}"

    @property
    def searchable(self) -> str:
        # The title and heading travel with the text. "Carryover" alone does not say it is about vacation.
        return f"{self.title}. {self.section}. {self.text}"


def load(folder: Path = CORPUS) -> list[Passage]:
    passages = []
    for path in sorted(Path(folder).glob("*.md")):
        _, front, body = path.read_text().split("---\n", 2)
        meta = yaml.safe_load(front)
        for block in body.split("\n## ")[1:]:
            heading, text = block.split("\n", 1)
            passages.append(Passage(meta["id"], meta["title"], heading.strip(), meta["audience"], " ".join(text.split())))
    return passages
