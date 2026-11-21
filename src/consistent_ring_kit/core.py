"""Core consistent-hash ring implementation.

Design notes
------------
The ring is stored as a sorted list of ``(hash, node_name)`` pairs.  A
``bisect`` search over that list is O(log n) per lookup and keeps the
implementation free of any tree structure that would be overkill for the
sizes this library is meant for (thousands of virtual nodes, not millions).

Virtual nodes are placed by hashing ``"<node>#<index>"``.  The ``#``
separator is deliberate: node names are user supplied and may contain any
character, but the combination ``name#index`` is unambiguous because the
index is always a base-10 integer with no leading zeros.  A node literally
named ``"a#1"`` therefore hashes differently from node ``"a"`` virtual node
``1``, which is what a caller would expect.

We use ``hashlib.sha1`` rather than the built-in ``hash`` because ``hash``
is salted per process for strings, which would make the ring layout
non-reproducible across runs.  SHA-1 is not used here for security, only
for a stable, well-distributed digest, so its cryptographic weaknesses are
irrelevant to this use.
"""

from __future__ import annotations

import bisect
import hashlib
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

__all__ = ["ConsistentRing", "RingNode"]


class RingNode:
    """A node on the ring together with its virtual-node positions.

    Instances are created by :meth:`ConsistentRing.add_node`; callers do
    not normally construct them directly.
    """

    __slots__ = ("name", "weight", "_hashes")

    def __init__(self, name: str, weight: int = 1) -> None:
        if not isinstance(name, str):
            raise TypeError("node name must be a str")
        if not name:
            raise ValueError("node name must not be empty")
        if not isinstance(weight, int) or isinstance(weight, bool):
            raise TypeError("weight must be an int")
        if weight < 1:
            raise ValueError("weight must be >= 1")
        self.name = name
        self.weight = weight
        self._hashes: List[int] = []

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return "RingNode(name={!r}, weight={!r})".format(self.name, self.weight)


class ConsistentRing:
    """A consistent hash ring with virtual nodes.

    Parameters
    ----------
    replicas:
        Number of virtual nodes created per unit of weight.  A node with
        weight ``w`` receives ``replicas * w`` virtual positions.
    """

    def __init__(self, replicas: int = 64) -> None:
        if not isinstance(replicas, int) or isinstance(replicas, bool):
            raise TypeError("replicas must be an int")
        if replicas < 1:
            raise ValueError("replicas must be >= 1")
        self.replicas = replicas
        self._nodes: Dict[str, RingNode] = {}
        # Parallel arrays kept sorted by ``_keys``.  Keeping the node name
        # alongside the hash avoids a second lookup during ``get``.
        self._keys: List[int] = []
        self._owners: List[str] = []

    # -- introspection -------------------------------------------------

    def __len__(self) -> int:
        """Return the number of nodes (not virtual nodes) on the ring."""
        return len(self._nodes)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._nodes

    def __iter__(self) -> Iterator[str]:
        """Iterate over node names in insertion order."""
        return iter(self._nodes)

    @property
    def node_names(self) -> List[str]:
        """Node names in insertion order."""
        return list(self._nodes)

    @property
    def virtual_node_count(self) -> int:
        """Total number of virtual nodes currently placed on the ring."""
        return len(self._keys)

    def get_node(self, name: str) -> Optional[RingNode]:
        """Return the :class:`RingNode` for ``name`` or ``None``."""
        return self._nodes.get(name)

    # -- mutation ------------------------------------------------------

    def add_node(self, name: str, weight: int = 1) -> RingNode:
        """Add ``name`` with the given ``weight`` and place its virtual nodes.

        Raises ``ValueError`` if the node already exists.  Use
        :meth:`remove_node` first if you want to change a weight.
        """
        if name in self._nodes:
            raise ValueError("node {!r} already exists".format(name))
        node = RingNode(name, weight)
        count = self.replicas * node.weight
        for index in range(count):
            h = _hash_key("{0}#{1}".format(name, index))
            node._hashes.append(h)
            position = bisect.bisect_left(self._keys, h)
            # Ties are theoretically possible but astronomically unlikely
            # with SHA-1; if one occurs we still keep the ring sorted and
            # the owner that was inserted first wins the lookup.
            self._keys.insert(position, h)
            self._owners.insert(position, name)
        self._nodes[name] = node
        return node

    def remove_node(self, name: str) -> bool:
        """Remove ``name`` and all of its virtual nodes.

        Returns ``True`` if the node was present, ``False`` otherwise.
        """
        node = self._nodes.pop(name, None)
        if node is None:
            return False
        # Rebuild rather than remove one-by-one: ``list.remove`` is O(n)
        # per virtual node, which would make removal O(n^2).
        dead = set(node._hashes)
        kept_keys: List[int] = []
        kept_owners: List[str] = []
        for h, owner in zip(self._keys, self._owners):
            if owner != name:
                kept_keys.append(h)
                kept_owners.append(owner)
        self._keys = kept_keys
        self._owners = kept_owners
        return True

    # -- lookup --------------------------------------------------------

    def get(self, key: str) -> Optional[str]:
        """Return the node name responsible for ``key``.

        Returns ``None`` when the ring is empty.
        """
        if not self._keys:
            return None
        h = _hash_key(key)
        index = bisect.bisect_right(self._keys, h)
        if index == len(self._keys):
            index = 0
        return self._owners[index]

    def get_many(self, keys: Iterable[str]) -> Dict[str, Optional[str]]:
        """Map each key to its owning node.  Preserves input order."""
        return {key: self.get(key) for key in keys}

    def distribution(self, keys: Iterable[str]) -> Dict[str, int]:
        """Count how many of ``keys`` fall on each node.

        Nodes with zero keys are included with a count of ``0``; this makes
        the result easy to eyeball when tuning ``replicas`` or weights.
        """
        counts: Dict[str, int] = {name: 0 for name in self._nodes}
        for key in keys:
            owner = self.get(key)
            if owner is not None:
                counts[owner] += 1
        return counts


def _hash_key(key: str) -> int:
    """Return a stable 64-bit hash of ``key``.

    SHA-1 is chosen for determinism across processes and platforms; see the
    module docstring.  We fold the digest down to 64 bits so the sorted
    list stays cache friendly and comparisons are cheap.
    """
    digest = hashlib.sha1(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")
