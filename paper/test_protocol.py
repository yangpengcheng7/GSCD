"""Standard-library checks for the paper launcher. No model, network or study data."""
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

PATH = Path(__file__).resolve().with_name("igscd.py")
spec = importlib.util.spec_from_file_location("paper_launcher", PATH)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class ProtocolTests(unittest.TestCase):
    def test_source_manifest(self):
        self.assertEqual(launcher.verify_files(), 37)
        launcher.check_protocol(launcher.PROTOCOL)

    def test_missing_groups_caught_without_loading_data(self):
        for dataset in ("starmap", "cosmx"):
            spec_copy = copy.deepcopy(launcher.PROTOCOL)
            del spec_copy["benchmarks"][dataset]["groups"]
            with self.subTest(dataset=dataset), self.assertRaisesRegex(ValueError, "groups"):
                launcher.check_protocol(spec_copy)

    def test_cannot_swap_the_initial_and_final_output(self):
        bad = copy.deepcopy(launcher.PROTOCOL)
        bad["table_columns"]["IGSCD"] = "prop_GSCD_raw.csv.gz"
        with self.assertRaisesRegex(ValueError, "filenames"):
            launcher.check_protocol(bad)

    def test_frozen_flags(self):
        for key in ("marker-top-n", "smooth-alpha", "temperature", "arc-m", "group-key"):
            with self.subTest(key=key):
                spec_copy = copy.deepcopy(launcher.PROTOCOL)
                spec_copy["fixed_flags"][key] = None
                with self.assertRaisesRegex(ValueError, key):
                    launcher.check_protocol(spec_copy)

    def test_dry_actions_never_start_a_fit(self):
        with patch.object(launcher.subprocess, "call") as call, \
             patch.object(launcher, "validate_fields") as fields, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launcher.main([]), 0)
            self.assertEqual(launcher.main(["check"]), 0)
            for series in ("full", "table1"):
                self.assertEqual(launcher.main(["plan", "--series", series]), 0)
            fields.assert_not_called()
            call.assert_not_called()

    def test_all_seed_and_dataset_plans_have_distinct_outputs(self):
        targets = set()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dataset in ("starmap", "cosmx"):
                for seed in (11, 22, 33, 44, 55):
                    for series in ("full", "table1"):
                        cmd, target = launcher.plan(series, dataset, seed, root, root)
                        self.assertNotIn(target, targets)
                        targets.add(target)
                        self.assertFalse(target.exists())
                        self.assertEqual(cmd[3:7], ["--dataset", dataset, "--seed", str(seed)])
                        self.assertTrue(Path(cmd[2]).is_file())
                        if series == "full":
                            self.assertEqual(Path(cmd[2]).name, "run_gscd.py")
                            flags = dict(zip(cmd[3::2], cmd[4::2]))
                            self.assertEqual(flags["--marker-top-n"], "50")
                            self.assertEqual(flags["--smooth-alpha"], "1")
                            self.assertEqual(flags["--group-key"], "sample_id")
                            self.assertEqual(flags["--temperature"], "0.1")
                        else:
                            self.assertEqual(Path(cmd[2]).name, "table1_driver.py")
        self.assertEqual(len(targets), 20)

    def test_validate_stops_before_the_driver(self):
        with patch.object(launcher.subprocess, "call") as call, \
             patch.object(launcher, "validate_fields") as fields, \
             patch.object(launcher.os, "name", "posix"), \
             patch.object(sys, "path", sys.path.copy()), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launcher.main(["validate", "--dataset", "cosmx"]), 0)
            fields.assert_called_once()
            call.assert_not_called()


class GridTests(unittest.TestCase):
    def setUp(self):
        self.ids = ["A__visium_like__x1_y0", "B__visium_like__x1_y0"]
        self.groups = ["A", "B"]
        self.coords = [[1., 0.], [1., 0.]]
        self.truth = self.ids[::-1]
        self.expected = {"input": 2, "groups": 2}

    def validate(self):
        launcher.check_observations(self.ids, self.groups, self.coords, self.truth, self.expected)

    def test_valid_ids_in_different_annotation_order(self):
        self.validate()

    def test_preflight_reads_groups_and_closes_the_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            truth = source / "truth.csv"
            truth.write_text("spot_id\n" + "\n".join(self.truth) + "\n", encoding="utf-8")
            fake = Mock()
            fake.n_obs = len(self.ids)
            fake.obs_names = self.ids
            groups = Mock()
            groups.isna.return_value.any.return_value = False
            groups.astype.return_value = self.groups
            fake.obs = {"sample_id": groups}
            coords = Mock(shape=(len(self.ids), 2))
            coords.tolist.return_value = self.coords
            fake.obsm = {"spatial": coords}
            ad = Mock()
            ad.read_h5ad.return_value = fake
            pa = Mock()
            pa.dataset_paths.return_value = {"truth": truth, "target": source / "target.h5ad"}
            with patch.dict(sys.modules, {"anndata": ad, "scripts.run_gscd": pa}), \
                 patch.dict(launcher.PROTOCOL["benchmarks"], {"test": self.expected}):
                launcher.validate_fields(source, "test")
                fake.file.close.assert_called_once()
                fake.obs = {}
                with self.assertRaisesRegex(ValueError, "Missing sample_id"):
                    launcher.validate_fields(source, "test")
                self.assertEqual(fake.file.close.call_count, 2)

    def test_group_labels_swapped_with_count_unchanged(self):
        self.groups.reverse()
        with self.assertRaisesRegex(ValueError, "field"):
            self.validate()

    def test_collapsed_fields(self):
        self.groups[0] = "B"
        with self.assertRaisesRegex(ValueError, "groups"):
            self.validate()

    def test_missing_group(self):
        self.groups[0] = ""
        with self.assertRaisesRegex(ValueError, "sample_id"):
            self.validate()

    def test_duplicate_target(self):
        self.ids[0] = self.ids[1]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.validate()

    def test_duplicate_truth(self):
        self.truth[0] = self.truth[1]
        with self.assertRaisesRegex(ValueError, "Annotation"):
            self.validate()

    def test_nonfinite_coordinates(self):
        self.coords[0][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "coordinates"):
            self.validate()


if __name__ == "__main__":
    unittest.main()
