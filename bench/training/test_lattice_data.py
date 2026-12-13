"""Adversarial checks for accidental joins in the offline pipeline."""

from tempfile import TemporaryDirectory
import unittest
from pathlib import Path

from lattice_data import frozen_graphs, graph_manifest
from fit_lattice import observations


class CohortChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("fixtures", "graphs", "gt"):
            (self.root / name).mkdir()
        scene = "ablation-fresh-v2-m0-0"
        self.table = self.root / "fixtures/scenes.tsv"
        self.table.write_text(f"{scene}\t-\t-\tv2-m0-0-demo\n")
        (self.root / "params.txt").write_text(f"{scene} 480 .6 2 2 0 .45 3 123 []\n")
        self.graph = self.root / "graphs" / (scene + ".e")
        self.graph.write_text("0 1 1 0 5\n")
        self.graph.with_suffix(".v").write_text("0 1 2 3 1 0 0 1 0 0\n1 2 3 4 1 0 0 1 1 2\n")
        (self.root / "gt" / (scene + ".csv")).write_text("0,0\n")

    def test_changed_pixels_are_not_silently_accepted(self):
        from lattice_data import verify_source_images
        for raw in (None, b"P5\n1 1\n255\nX"):
            if raw:
                (self.table.parent / (self.graph.stem + ".pgm")).write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "source pixels"):
                verify_source_images(self.root)

    def test_same_names_different_observations(self):
        _, original = graph_manifest(self.root)
        self.graph.write_text("0 1 1 0 4\n")
        _, changed = graph_manifest(self.root)
        self.assertNotEqual(original, changed)
        with self.assertRaisesRegex(ValueError, "frozen cohort"):
            frozen_graphs(self.root)

    def test_foreign_and_unpaired(self):
        foreign = self.root / "graphs/ablation-foreign.e"
        foreign.write_text("0 1 1 0 4\n")
        with self.assertRaisesRegex(ValueError, "unpaired"):
            graph_manifest(self.root)
        foreign.unlink()
        self.graph.unlink()
        with self.assertRaisesRegex(ValueError, "unpaired"):
            graph_manifest(self.root)

    def test_duplicate_scene(self):
        self.table.write_text(self.table.read_text() * 2)
        with self.assertRaisesRegex(ValueError, "Duplicate scene"):
            graph_manifest(self.root)

    def test_negative_or_duplicate_endpoint(self):
        for edges in ("-1 1 1 0 5\n", "0 1 1 0 5\n1 0 -1 0 5\n"):
            self.graph.write_text(edges)
            with self.assertRaisesRegex(ValueError, "endpoints"):
                observations(self.graph)

    def test_malformed_truth(self):
        with self.assertRaisesRegex(ValueError, "reference lattice"):
            observations(self.graph)


if __name__ == "__main__":
    unittest.main()
