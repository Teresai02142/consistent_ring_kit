import unittest

from consistent_ring_kit import ConsistentRing, RingNode


class TestConstruction(unittest.TestCase):
    def test_default_replicas(self):
        ring = ConsistentRing()
        self.assertEqual(ring.replicas, 64)

    def test_rejects_bad_replicas(self):
        with self.assertRaises(TypeError):
            ConsistentRing(replicas="64")
        with self.assertRaises(ValueError):
            ConsistentRing(replicas=0)
        with self.assertRaises(ValueError):
            ConsistentRing(replicas=-1)
        # bool is an int subclass; reject it explicitly.
        with self.assertRaises(TypeError):
            ConsistentRing(replicas=True)

    def test_empty_ring_returns_none(self):
        ring = ConsistentRing()
        self.assertIsNone(ring.get("anything"))
        self.assertEqual(len(ring), 0)
        self.assertEqual(ring.virtual_node_count, 0)


class TestNodeManagement(unittest.TestCase):
    def test_add_and_contains(self):
        ring = ConsistentRing(replicas=4)
        node = ring.add_node("alpha")
        self.assertIsInstance(node, RingNode)
        self.assertEqual(node.name, "alpha")
        self.assertEqual(node.weight, 1)
        self.assertIn("alpha", ring)
        self.assertNotIn("beta", ring)
        self.assertEqual(ring.virtual_node_count, 4)
        self.assertEqual(len(ring), 1)

    def test_duplicate_add_raises(self):
        ring = ConsistentRing(replicas=4)
        ring.add_node("alpha")
        with self.assertRaises(ValueError):
            ring.add_node("alpha")

    def test_weight_scales_virtual_nodes(self):
        ring = ConsistentRing(replicas=8)
        ring.add_node("heavy", weight=3)
        self.assertEqual(ring.virtual_node_count, 24)

    def test_rejects_bad_weight(self):
        ring = ConsistentRing()
        with self.assertRaises(ValueError):
            ring.add_node("x", weight=0)
        with self.assertRaises(TypeError):
            ring.add_node("x", weight=1.5)
        with self.assertRaises(TypeError):
            ring.add_node("x", weight=True)

    def test_rejects_bad_name(self):
        ring = ConsistentRing()
        with self.assertRaises(ValueError):
            ring.add_node("")
        with self.assertRaises(TypeError):
            ring.add_node(123)

    def test_remove_node(self):
        ring = ConsistentRing(replicas=4)
        ring.add_node("alpha")
        ring.add_node("beta")
        self.assertTrue(ring.remove_node("alpha"))
        self.assertFalse(ring.remove_node("alpha"))
        self.assertNotIn("alpha", ring)
        self.assertIn("beta", ring)
        self.assertEqual(ring.virtual_node_count, 4)

    def test_remove_only_node_empties_ring(self):
        ring = ConsistentRing(replicas=4)
        ring.add_node("alpha")
        ring.remove_node("alpha")
        self.assertIsNone(ring.get("key"))
        self.assertEqual(ring.virtual_node_count, 0)

    def test_iteration_is_insertion_order(self):
        ring = ConsistentRing(replicas=2)
        ring.add_node("c")
        ring.add_node("a")
        ring.add_node("b")
        self.assertEqual(list(ring), ["c", "a", "b"])
        self.assertEqual(ring.node_names, ["c", "a", "b"])

    def test_get_node(self):
        ring = ConsistentRing(replicas=2)
        node = ring.add_node("alpha")
        self.assertIs(ring.get_node("alpha"), node)
        self.assertIsNone(ring.get_node("missing"))


class TestLookup(unittest.TestCase):
    def test_single_node_owns_everything(self):
        ring = ConsistentRing(replicas=8)
        ring.add_node("only")
        for key in ["a", "b", "c", "", "unicode-\u00e9"]:
            self.assertEqual(ring.get(key), "only")

    def test_lookup_is_deterministic(self):
        ring = ConsistentRing(replicas=16)
        ring.add_node("alpha")
        ring.add_node("beta")
        ring.add_node("gamma")
        first = [ring.get("key-{}".format(i)) for i in range(200)]
        second = [ring.get("key-{}".format(i)) for i in range(200)]
        self.assertEqual(first, second)

    def test_all_owners_are_known_nodes(self):
        ring = ConsistentRing(replicas=16)
        names = ["alpha", "beta", "gamma"]
        for name in names:
            ring.add_node(name)
        for i in range(500):
            owner = ring.get("k{}".format(i))
            self.assertIn(owner, names)

    def test_distribution_is_reasonably_balanced(self):
        ring = ConsistentRing(replicas=128)
        for name in ["alpha", "beta", "gamma", "delta"]:
            ring.add_node(name)
        counts = ring.distribution("key-{}".format(i) for i in range(2000))
        # With 128 virtual nodes per host, no host should be starved or
        # hog the ring.  The bounds are loose on purpose: the point is to
        # catch a broken hash, not to pin down exact counts.
        for name, count in counts.items():
            self.assertGreater(count, 200, "{} got {}".format(name, count))
            self.assertLess(count, 800, "{} got {}".format(name, count))
        self.assertEqual(sum(counts.values()), 2000)

    def test_weights_shift_distribution(self):
        ring = ConsistentRing(replicas=64)
        ring.add_node("light", weight=1)
        ring.add_node("heavy", weight=4)
        counts = ring.distribution("key-{}".format(i) for i in range(2000))
        self.assertGreater(counts["heavy"], counts["light"])

    def test_removal_moves_only_removed_nodes_keys(self):
        ring = ConsistentRing(replicas=32)
        ring.add_node("alpha")
        ring.add_node("beta")
        ring.add_node("gamma")
        before = {k: ring.get(k) for k in ("k{}".format(i) for i in range(300))}
        ring.remove_node("beta")
        after = {k: ring.get(k) for k in ("k{}".format(i) for i in range(300))}
        for key, owner in before.items():
            if owner != "beta":
                # Keys not owned by the removed node must not move.
                self.assertEqual(after[key], owner, key)
            else:
                self.assertIn(after[key], ("alpha", "gamma"))

    def test_get_many_preserves_keys(self):
        ring = ConsistentRing(replicas=8)
        ring.add_node("alpha")
        result = ring.get_many(["a", "b", "c"])
        self.assertEqual(set(result), {"a", "b", "c"})
        self.assertEqual(result["a"], "alpha")

    def test_distribution_includes_empty_nodes(self):
        ring = ConsistentRing(replicas=4)
        ring.add_node("alpha")
        ring.add_node("beta")
        counts = ring.distribution([])
        self.assertEqual(counts, {"alpha": 0, "beta": 0})

    def test_unicode_and_awkward_keys(self):
        ring = ConsistentRing(replicas=8)
        ring.add_node("alpha")
        ring.add_node("beta")
        awkward = ["", "\u00e9", "\U0001f600", "a\x00b", "#", "a#1"]
        for key in awkward:
            self.assertIn(ring.get(key), ("alpha", "beta"))

    def test_node_named_like_virtual_node(self):
        # A node literally named "a#1" must not collide with node "a"'s
        # first virtual node.  Both nodes stay reachable.
        ring = ConsistentRing(replicas=4)
        ring.add_node("a")
        ring.add_node("a#1")
        owners = {ring.get("k{}".format(i)) for i in range(200)}
        self.assertTrue(owners.issubset({"a", "a#1"}))
        self.assertIn("a", owners)
        self.assertIn("a#1", owners)


if __name__ == "__main__":
    unittest.main()
