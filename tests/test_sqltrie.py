"""Tests for `sqltrie` package."""

import datetime as dt
import os
import uuid
from functools import cached_property

import pytest

from sqltrie import (
    UNCHANGED,
    Change,
    JSONTrie,
    PyGTrie,
    ShortKeyError,
    SQLiteTrie,
    TrieNode,
)


@pytest.mark.parametrize("cls", [SQLiteTrie, PyGTrie])
def test_trie(cls):
    trie = cls()

    trie[("foo",)] = b"foo-value"
    trie[("foo", "bar", "baz")] = b"baz-value"

    assert len(trie) == 2
    assert trie[("foo",)] == b"foo-value"
    with pytest.raises(ShortKeyError):
        trie[("foo", "bar")]  # pylint: disable=pointless-statement
    assert trie[("foo", "bar", "baz")] == b"baz-value"

    del trie[("foo",)]
    assert len(trie) == 1
    assert trie[("foo", "bar", "baz")] == b"baz-value"

    with pytest.raises(ShortKeyError):
        trie[("foo",)]  # pylint: disable=pointless-statement

    with pytest.raises(ShortKeyError):
        trie[("foo", "bar")]  # pylint: disable=pointless-statement

    with pytest.raises(KeyError):
        trie[("non-existent",)]  # pylint: disable=pointless-statement

    with pytest.raises(KeyError):
        trie[("foo", "non-existent")]  # pylint: disable=pointless-statement

    assert trie.longest_prefix(()) is None
    assert trie.longest_prefix(("non-existent",)) is None
    assert trie.longest_prefix(("foo",)) is None
    assert trie.longest_prefix(("foo", "non-existent")) is None
    assert trie.longest_prefix(("foo", "bar", "baz", "qux")) == (
        ("foo", "bar", "baz"),
        b"baz-value",
    )

    assert set(trie.items()) == {
        (("foo", "bar", "baz"), b"baz-value"),
    }
    assert set(trie.items(shallow=True)) == {
        (("foo", "bar", "baz"), b"baz-value"),
    }
    assert set(trie.items(("foo",))) == {
        (("foo", "bar", "baz"), b"baz-value"),
    }
    assert set(trie.items(("foo", "bar"))) == {
        (("foo", "bar", "baz"), b"baz-value"),
    }
    assert set(trie.items(("foo", "bar", "baz"))) == {
        (("foo", "bar", "baz"), b"baz-value"),
    }

    assert set(trie.view(("foo",)).items()) == {
        (("bar", "baz"), b"baz-value"),
    }
    assert set(trie.view(("foo", "bar", "baz")).items()) == {
        ((), b"baz-value"),
    }

    assert list(trie.ls(())) == [("foo",)]
    assert list(trie.ls(("foo",))) == [("foo", "bar")]
    assert list(trie.ls(("foo", "bar"))) == [("foo", "bar", "baz")]

    assert not list(trie.diff(("foo",), ("foo",)))
    assert list(trie.diff(("foo",), ("foo",), with_unchanged=True)) == [
        Change(
            typ=UNCHANGED,
            old=TrieNode(key=("bar", "baz"), value=b"baz-value"),
            new=TrieNode(key=("bar", "baz"), value=b"baz-value"),
        ),
    ]


@pytest.mark.parametrize("cls", [SQLiteTrie, PyGTrie])
def test_set_get(cls):
    trie = cls()

    trie[("foo", "bar")] = b"1"
    with pytest.raises(ShortKeyError):
        trie[()]  # pylint: disable=pointless-statement
    with pytest.raises(ShortKeyError):
        trie[("foo",)]  # pylint: disable=pointless-statement
    assert trie[("foo", "bar")] == b"1"

    trie[("foo",)] = b"2"
    with pytest.raises(ShortKeyError):
        trie[()]  # pylint: disable=pointless-statement
    assert trie[("foo",)] == b"2"
    assert trie[("foo", "bar")] == b"1"

    trie[("foo'bar",)] = b"2"
    assert trie[("foo'bar",)] == b"2"


@pytest.mark.parametrize("cls", [SQLiteTrie, PyGTrie])
def test_set_get_root(cls):
    trie = cls()

    trie[()] = b"root"
    assert trie[()] == b"root"
    del trie[()]
    with pytest.raises(KeyError):
        trie[()]  # pylint: disable=pointless-statement


@pytest.mark.parametrize("cls", [SQLiteTrie, PyGTrie])
def test_has_node(cls):
    trie = cls()

    trie[("foo", "bar")] = b"1"
    assert trie.has_node(())
    assert trie.has_node(("foo",))
    assert trie.has_node(("foo", "bar"))
    assert not trie.has_node(("qux",))
    assert not trie.has_node(("foo", "qux"))
    assert not trie.has_node(("foo", "bar", "qux"))
    assert not trie.has_node(("foo", "bar", "qux", "xyz"))


def test_open(tmp_path):
    path = os.fspath(tmp_path / "db")
    trie = SQLiteTrie.open(path)

    assert len(trie) == 0

    trie[("foo",)] = b"foo-value"
    trie[("foo", "bar", "baz")] = b"baz-value"

    trie.commit()

    assert trie._ids == {(): 1, ("foo",): 2, ("foo", "bar"): 3}
    assert trie._local.conn
    trie.close()
    assert not trie._ids
    assert not hasattr(trie._local, "conn")

    trie = SQLiteTrie.open(path)

    assert len(trie) == 2

    assert trie[("foo",)] == b"foo-value"
    assert trie[("foo", "bar", "baz")] == b"baz-value"

    assert not trie._ids
    assert trie._local.conn
    trie.close()
    assert not trie._ids
    assert not hasattr(trie._local, "conn")


@pytest.mark.parametrize("cls", [SQLiteTrie, PyGTrie])
def test_view(cls):
    trie = cls()

    view = trie.view(("a",))
    assert not list(view.items())

    view = trie.view(("a", "b"))
    assert not list(view.items())

    view = trie.view(("a", "b", "c"))
    assert not list(view.items())


class _JSONSQLiteTrie(JSONTrie):
    @cached_property
    def _trie(self):
        return SQLiteTrie()

    @classmethod
    def open(cls, path):
        ret = cls()
        ret._trie = SQLiteTrie.open(path)
        return ret


def test_json_trie_round_trip():
    trie = _JSONSQLiteTrie()

    trie[("dict",)] = {"a": [1, 2, {"b": "café"}]}
    trie[("text",)] = "café"
    trie[("num",)] = 42

    assert trie[("dict",)] == {"a": [1, 2, {"b": "café"}]}
    assert trie[("text",)] == "café"
    assert trie[("num",)] == 42
    trie.close()


def test_json_trie_datetime_and_uuid_values():
    trie = _JSONSQLiteTrie()

    trie[("stamp",)] = dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc)
    trie[("id",)] = uuid.UUID(int=0)

    # Serialized to their string forms, which is what reads back.
    assert trie[("stamp",)] == "2020-01-01T00:00:00+00:00"
    assert trie[("id",)] == "00000000-0000-0000-0000-000000000000"
    trie.close()
