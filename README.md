# consistent_ring_kit

A dependency-free consistent hash ring with weighted virtual nodes, for
stable key-to-node assignment.

```python
from consistent_ring_kit import ConsistentRing

ring = ConsistentRing(replicas=64)
ring.add_node("cache-a")
ring.add_node("cache-b", weight=2)

ring.get("user:42")          # -> 'cache-b' (or 'cache-a')
ring.get_many(["x", "y"])    # -> {'x': ..., 'y': ...}
ring.distribution(["x", "y"])  # -> {'cache-a': 1, 'cache-b': 1}

ring.remove_node("cache-a")
ring.virtual_node_count       # -> 128
```

## Why this exists

When you shard a cache or a set of workers by `hash(key) % N`, changing `N`
remaps almost every key. A consistent hash ring remaps only the keys that
belonged to the node you added or removed. The cost is a slightly less even
split, which is why the ring uses virtual nodes: each real node claims many
positions on a 64-bit circle, so the load evens out and weighting a node
just means giving it proportionally more positions.

## The trade-off

`ConsistentRing` keeps a sorted Python list of `(hash, node)` pairs and does
a `bisect` per lookup. That is O(log n) per `get` and O(n) per `add_node`
or `remove_node`, which is the right shape for the intended workload:
lookups dominate, membership changes are rare. If you need to mutate a ring
of millions of virtual nodes continuously, a balanced tree would be a better
fit and this library is not that.

## The edge you will hit

Removing a node is not free even though it is rare: `remove_node` rebuilds
the internal arrays, so it is O(n) in the number of virtual nodes. Also,
node names are hashed as `"<name>#<index>"`, so a node named `a#1` is a
different node from node `a`'s first virtual node — the two do not collide,
and both remain reachable. Empty rings return `None` from `get`; there is
no fallback node.

## API

- `ConsistentRing(replicas=64)` — construct a ring. `replicas` is the
  number of virtual nodes per unit of weight and must be a positive `int`.
- `ring.add_node(name, weight=1) -> RingNode` — add a node. Raises
  `ValueError` if `name` already exists, `weight` is below 1, or `name` is
  empty; raises `TypeError` for non-`str` names and non-`int` weights.
- `ring.remove_node(name) -> bool` — remove a node, returning whether it
  was present.
- `ring.get(key) -> str | None` — owner of `key`, or `None` on an empty
  ring.
- `ring.get_many(keys) -> dict[str, str | None]` — owner of each key.
- `ring.distribution(keys) -> dict[str, int]` — count of keys per node,
  including nodes with zero keys.
- `ring.node_names -> list[str]`, `ring.virtual_node_count -> int`,
  `len(ring)`, `name in ring`, `iter(ring)` (insertion order).
- `ring.get_node(name) -> RingNode | None`.

## Design notes

The window stores values eagerly rather than keeping running aggregates. Running
sums drift with floating point over long streams, and recomputing from a small
buffer is cheap enough that the drift is not worth the speed.

## Limitations

Values are coerced to floats, so very large integers lose precision. If you need
exact integer aggregates over a window, this is the wrong tool.

## Contributing

Issues and pull requests are welcome. Please keep the dependency list empty —
that constraint is the point of the project, not an oversight.

