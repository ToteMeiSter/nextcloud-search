"""The switch cases of the Russian language addition, over the real band run.

The machinery this file drives is the one ``test_czech_switch.py`` drives for
Czech; this file holds the Russian half of the same questions, and nothing
more. Three cases, and they are the three an installation can be in:

* **A stock of schema 3 without ru is left alone.** Fourteen fields on disk,
  the language mark ``de,en``, and the running code expects schema 4: the pair
  ``("3", "4")`` of ``LEGACY_SCHEMA_STEPS`` reads the difference as legacy, the
  band run answers NOTHING_TO_REBUILD, and the directory keeps its fourteen
  fields. The upgrade must not cost a rebuild for a language nobody asked for.
* **Switching ru on is a re-analysis, not a crawl.** The band run carries the
  stored ``body_de`` text into a fifteen field directory, the Snowball chain of
  ``russian`` re-analyses it, and an inflection of the stored word finds the
  document through the field plan the marks describe.
* **Switching ru off rebuilds as well.** The directory keeps ``body_ru`` in its
  schema and leaves it empty, and the query plan stops naming it.

What is NOT repeated here: the byte for byte vector stock assertions and the
half filled target cases. Those hold the machinery itself, not the language,
and ``test_czech_switch.py`` runs them against the same band run this file
calls; a second copy would be a second way of testing one mechanism.
"""

from __future__ import annotations

import gc
import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from tantivy import Document, Index

from conftest import CONSTITUENTS, open_schema_2_index, open_schema_3_index, write_wordlist
from findling.api.resources import field_plan_for
from findling.config import settings
from findling.index.open import LANGUAGES_MARK, SCHEMA_MARK, expected_versions, open_index
from findling.index.rebuild import NOTHING_TO_REBUILD, REBUILD_THROUGH, rebuild_the_index
from findling.index.schema import (
    FIELD_BODY_CS,
    FIELD_BODY_DE,
    FIELD_BODY_EN,
    FIELD_BODY_RU,
    FIELD_EXT,
    FIELD_FILE_ID,
    FIELD_MTIME,
    FIELD_NAME,
    FIELD_PATH,
    FIELD_STORAGE_ID,
    FIELD_TITLE,
)
from findling.query.rewrite import FieldPlan, build_query
from findling.store.repo import Store, open_store

# The field counts of the layouts, written out rather than read from the schema
# module: the claim is about what lies on disk, and a count taken from
# build_schema() would move with it.
FIELDS_OF_SCHEMA_3 = 14
FIELDS_OF_SCHEMA_4 = 15

# The Russian document of the switch. The genitive of the two nouns, so the
# flat query in another case form reaches it only through a chain that stems,
# and the German and English chains do not.
RUSSIAN_BODY = "Договору поставки товара на складе"
GERMAN_BODY = "Der Mietvertrag gilt."

# The documents of the staged stock. One Russian, one German, so a hit through
# the Russian chain can be told apart from a coincidence of the legacy pair.
BODIES = {1: RUSSIAN_BODY, 2: GERMAN_BODY}


@pytest.fixture(autouse=True)
def _cold_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every case resolves the settings itself, on an environment nobody else set."""
    for name in ("FINDLING_MIN_FREE_BYTES", "FINDLING_LANGUAGES"):
        monkeypatch.delenv(name, raising=False)
    settings.cache_clear()


def _languages(monkeypatch: pytest.MonkeyPatch, languages: str) -> None:
    monkeypatch.setenv("FINDLING_LANGUAGES", languages)
    settings.cache_clear()


def _fields_on_disk(directory: Path) -> int:
    """How many fields the schema tantivy persisted in this directory carries."""
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    return len(meta["schema"])


def _stage(index: Index, bodies: Mapping[int, str]) -> None:
    """Write documents the way the writer of 1.4.2 did: body_de stored, body_en beside it."""
    writer = index.writer(heap_size=15_000_000, num_threads=1)
    for file_id, body in bodies.items():
        document = Document()
        document.add_unsigned(FIELD_FILE_ID, file_id)
        document.add_unsigned(FIELD_STORAGE_ID, 1)
        document.add_text(FIELD_NAME, f"Akte-{file_id}.pdf")
        document.add_text(FIELD_TITLE, f"Akte {file_id}")
        document.add_text(FIELD_PATH, f"/Akten/Akte-{file_id}.pdf")
        document.add_text(FIELD_EXT, "pdf")
        document.add_text(FIELD_BODY_DE, body)
        document.add_text(FIELD_BODY_EN, body)
        document.add_integer(FIELD_MTIME, 1_700_000_000 + file_id)
        writer.add_document(document)
    writer.commit()
    writer.wait_merging_threads()


def _schema_volume(volume: Path, opener, marks: Mapping[str, str], bodies: Mapping[int, str]) -> Store:
    """A live directory of the given schema with these documents, and these marks.

    The marks are written after the seed, because the seed only fills what is
    missing: an installation has a database that already carries them.
    """
    digest = write_wordlist(volume)
    live = opener(volume / "index")
    _stage(live, bodies)
    del live
    gc.collect()
    store = open_store(volume / "state.db", meta=expected_versions(digest, ",".join(settings().languages)))
    for key, value in marks.items():
        store.write_meta(key, value)
    return store


def _run(store: Store) -> str:
    """One run of the real band run, led by callbacks that do what a quiet poller does."""
    return rebuild_the_index(
        store,
        stand_down=lambda: True,
        arm=lambda: None,
        drop_read_side=lambda: None,
        let_read_side_open=lambda: None,
    )


def _live() -> Index:
    index = open_index(settings().index_dir, CONSTITUENTS)
    index.reload()
    return index


def _found(index: Index, text: str, plan: FieldPlan) -> set[int]:
    """The file ids a search line finds through the search path, with this plan."""
    rewritten = build_query(index, text, plan=plan)
    assert rewritten.errors == []
    if rewritten.query is None:
        return set()
    searcher = index.searcher()
    hits = searcher.search(rewritten.query, limit=10).hits
    return {int(searcher.doc(address).to_dict()[FIELD_FILE_ID][0]) for _score, address in hits}  # pyright: ignore[reportArgumentType]


def test_a_schema_3_stock_without_ru_is_not_rebuilt(volume: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The upgrade promise of the pair ("3", "4"): fourteen fields stay fourteen.

    The stored mark 3 is no difference under this code, the language mark did
    not move either, so the band run answers NOTHING_TO_REBUILD and the
    directory on disk is untouched. The empty body_ru a schema 3 directory
    carries is reached only once ru is switched on, which is a drift of the
    language mark and the one case that does rebuild.
    """
    _languages(monkeypatch, "de,en")
    store = _schema_volume(volume, open_schema_3_index, {SCHEMA_MARK: "3", LANGUAGES_MARK: "de,en"}, BODIES)
    verdict = _run(store)
    marks = store.read_meta()
    store.close()
    index = _live()
    plan = field_plan_for(marks, index)

    assert verdict == NOTHING_TO_REBUILD
    assert marks[SCHEMA_MARK] == "3"
    assert marks[LANGUAGES_MARK] == "de,en"
    assert _fields_on_disk(volume / "index") == FIELDS_OF_SCHEMA_3
    assert FIELD_BODY_RU not in plan.fields


def test_switching_ru_on_rebuilds_and_finds_the_inflection(volume: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """de,en to de,en,ru over the band run: the Russian chain answers.

    The staged stock carries the genitive ``Договору`` in the stored body; the
    query names the nominative ``договор``. Only a chain that stems the case
    endings puts both on one term, which is the case the language exists for.
    """
    _languages(monkeypatch, "de,en,ru")
    store = _schema_volume(volume, open_schema_2_index, {SCHEMA_MARK: "2", LANGUAGES_MARK: "de,en"}, BODIES)
    verdict = _run(store)
    marks = store.read_meta()
    store.close()
    index = _live()
    plan = field_plan_for(marks, index)

    assert settings().languages == ("de", "en", "ru")
    assert verdict == REBUILD_THROUGH
    assert _fields_on_disk(volume / "index") == FIELDS_OF_SCHEMA_4
    assert marks[SCHEMA_MARK] == "4"
    assert marks[LANGUAGES_MARK] == "de,en,ru"
    assert FIELD_BODY_RU in plan.fields
    assert FIELD_BODY_CS not in plan.fields
    assert _found(index, "договор поставки", plan) == {1}
    assert _found(index, "договора", plan) == {1}


def test_switching_ru_off_rebuilds_again_and_leaves_body_ru_empty(
    volume: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Taking ru out of the set is a language mark difference like any other."""
    _languages(monkeypatch, "de,en,ru")
    store = _schema_volume(volume, open_schema_2_index, {SCHEMA_MARK: "2", LANGUAGES_MARK: "de,en"}, BODIES)
    verdict_on = _run(store)
    store.close()

    _languages(monkeypatch, "de,en")
    store = open_store(volume / "state.db")
    verdict_off = _run(store)
    marks = store.read_meta()
    store.close()
    index = _live()
    plan = field_plan_for(marks, index)

    assert verdict_on == REBUILD_THROUGH
    assert verdict_off == REBUILD_THROUGH
    assert marks[SCHEMA_MARK] == "4"
    assert marks[LANGUAGES_MARK] == "de,en"
    assert index.searcher().terms_with_prefix(FIELD_BODY_RU, "", limit=1) == []
    assert FIELD_BODY_RU not in plan.fields
