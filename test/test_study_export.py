"""Run with a Python environment containing matplotlib and numpy."""
import copy
from types import SimpleNamespace
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

sys.dont_write_bytecode = True

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/charts/export_dual_study.py"
spec = importlib.util.spec_from_file_location("study_export", SCRIPT)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


def panel(identity):
    return {"id": identity, "title": identity, "kind": "lines", "xlabel": "x", "ylabel": "error",
            "opts": {"log_y": False}, "data": {"series": [{"name": "error", "x": [0, 1], "y": [1, 2]}]}}


def sets():
    return [{"meta": {"representation": rep, "design_sha256": "same"},
             "panels": [panel("first"), panel("second")]} for rep in exporter.REPS]


class StudyExportTests(unittest.TestCase):
    def test_weighted_objective_is_separate_and_sums_to_total(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loss.csv"
            path.write_text("iteration,total,bc,pde,supervised,weighted_pde,weighted_supervised\n1,23,7,1,2,21,2\n2,12.5,3,0.5,2,10.5,2\n")
            h = exporter.load_training_history(path)
            with patch.object(exporter.plt, "close") as close:
                exporter.render_training_history(h, "eigenvalue", "Eigenvalue", Path(directory)/"history")
                fig = close.call_args.args[0]
                self.assertEqual(len(fig.axes), 2)
                self.assertEqual(len(fig.axes[0].lines), 3)
                self.assertIn("Solution supervision (raw)", fig.axes[1].get_legend_handles_labels()[1])
                self.assertNotIn("Initial conditions (diagnostic)", fig.axes[0].get_legend_handles_labels()[1])
            exporter.plt.close(fig)
            path.write_text(path.read_text().replace("1,23,", "1,99,"))
            with self.assertRaisesRegex(ValueError, "do not match total"):
                exporter.load_training_history(path)

    def test_initial_condition_contribution_joins_the_objective_when_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"loss.csv"
            header = "iteration,total,bc,pde,supervised,weighted_pde,weighted_bc,weighted_supervised\n"
            path.write_text(header + "1,30,7,1,2,21,7,2\n2,15.5,3,0.5,2,10.5,3,2\n")
            history = exporter.load_training_history(path)
            with patch.object(exporter.plt, "close"):
                exporter.render_training_history(history, "eigenvalue", "Example", Path(directory)/"history")
                fig = exporter.plt.gcf()
                self.assertIn("Weighted initial-condition contribution", fig.axes[0].get_legend_handles_labels()[1])
                self.assertIn("Initial conditions (raw)", fig.axes[1].get_legend_handles_labels()[1])
            exporter.plt.close("all")
            path.write_text(header + "1,23,7,1,2,21,7,2\n")  # total omits the recorded initial-condition contribution
            with self.assertRaisesRegex(ValueError, "do not match total"):
                exporter.load_training_history(path)

    def test_canonical_power_series_can_have_distinct_loss(self):
        left, _ = sets()
        right = copy.deepcopy(left)
        left["meta"]["coefficient_weighting"] = "uniform"
        right["meta"]["coefficient_weighting"] = "descending"
        self.assertEqual(len(list(exporter.pair_panels(left, right))), 2)

    def test_single_variant_report_retains_evaluation_panels(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = root / "jobs/gen-showcase-eigenvalue"
            job.mkdir(parents=True)
            _, saved = sets()
            (job / "panelset.json").write_text(json.dumps(saved))
            target, manifest = exporter.build(SimpleNamespace(date="2026-11-06", output=root/"report",
                panel_data=[], geometry_root=[root/"jobs"], training_root=[]))
            self.assertEqual(len(manifest["standalone_results"]), 1)
            self.assertEqual(len(manifest["standalone_results"][0]["figures"]), 2)
            self.assertIn("Individual result", target.read_text())

    def test_export_ships_external_browser_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            target, manifest = exporter.build(SimpleNamespace(
                date="2026-11-03", output=Path(directory),
                panel_data=[], geometry_root=[], training_root=[],
            ))
            page = target.read_text()
            self.assertNotIn("<style>", page)
            self.assertNotIn("<script>", page)
            self.assertNotIn("$date", page)
            self.assertIn('href="ui/study.css"', page)
            self.assertIn('src="ui/study.js"', page)
            self.assertEqual((target.parent / "ui/study.css").read_bytes(),
                             (exporter.UI_DIR / "study.css").read_bytes())
            self.assertEqual((target.parent / "ui/study.js").read_bytes(),
                             (exporter.UI_DIR / "dist/study.js").read_bytes())


    def test_disk_overlay_and_radial_guides_are_rendered(self):
        p = {"id": "saddle-plane", "title": "Saddle", "kind": "heatmap", "xlabel": "τ", "ylabel": "Δ",
             "opts": {"log_color": True, "floor_val": 1e-6, "contour_levels": [.1]},
             "data": {"matrix": [[.01,.2],[.02,.3]], "x_values": [-1.,1.], "y_values": [-1.,1.],
                      "training_patch": {"kind": "disk", "center": [0.,0.], "radius": .3, "points": [[0.,0.],[.1,.1]]}}}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(exporter.plt, "close") as close:
                exporter.render_pair((p, copy.deepcopy(p)), Path(directory)/"disk")
                fig = close.call_args.args[0]
                self.assertEqual([circle.get_radius() for circle in fig.axes[0].patches], [.3])
                self.assertIn("training equations", fig.axes[0].get_legend_handles_labels()[1])
            exporter.plt.close(fig)
            curve = panel("shells")
            curve["opts"] = {"log_y": True, "horizontal_lines": [{"value": .1,"label": "tolerance"}],
                             "vertical_lines": [{"value": .3,"label": "patch edge"}]}
            with patch.object(exporter.plt, "close") as close:
                exporter.render_pair((curve, copy.deepcopy(curve)), Path(directory)/"shells")
                fig = close.call_args.args[0]
                self.assertIn("tolerance", fig.axes[0].get_legend_handles_labels()[1])
                self.assertIn("patch edge", fig.axes[0].get_legend_handles_labels()[1])
                self.assertLess(fig.axes[0].get_ylim()[0], .1)
            exporter.plt.close(fig)

    def test_contours_use_fixed_levels_shared_by_the_figure(self):
        log = exporter.np.log10
        narrow = log(exporter.np.array([[.28, .9], [1.0, exporter.FAILED_POINT_CAP]]))
        wide = log(exporter.np.array([[3e-4, .05], [.6, 1.3]]))
        # 1, 2 and 5 × 10^k inside the range; failed points are ignored.
        self.assertEqual(exporter.fixed_levels([narrow], True), [.5])
        # A figure's panels share one set: the union of their ranges, never each panel's own.
        shared = exporter.fixed_levels([narrow, wide], True, skip=[.1])
        self.assertEqual(shared, [5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, .2, .5, 1.0])
        self.assertNotIn(.1, shared)  # drawn separately as the thick tolerance line
        self.assertEqual([exporter.is_decade(v) for v in (1e-3, 2e-3, .5, 1.0)], [True, False, False, True])
        # Too many fine levels: whole decades only, then every other decade.
        self.assertEqual(exporter.fixed_levels([log(exporter.np.array([[3e-9, .4]]))], True),
                         [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .1])
        self.assertEqual(exporter.fixed_levels([exporter.np.zeros((2, 2))], True), [])
        self.assertEqual(exporter.fixed_levels([exporter.np.array([[1., 30.]])], False), [2., 5., 10., 20.])

    def test_paired_layout_always_places_power_series_first(self):
        row = exporter.paired_figure_row("model", "Model", {
            "eigenvalue": "<figure>EV result</figure>",
            "power_series": "<figure>PS result</figure>",
        })
        self.assertLess(row.index("PS result"), row.index("EV result"))
        self.assertIn('class="figure-pair"', row)
        missing = exporter.paired_figure_row("model", "Model", {"eigenvalue": "<figure>EV result</figure>"})
        self.assertLess(missing.index("No saved result"), missing.index("EV result"))

    def test_variant_export_includes_three_matched_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            import json
            for rep in exporter.ALL_REPS:
                data = {"meta": {"representation": rep, "design_sha256": "same"}, "panels": [panel("first")]}
                (root / f"example_{rep}.json").write_text(json.dumps(data))
            target, manifest = exporter.build(SimpleNamespace(
                date="2026-11-06", output=root / "web", panel_data=[root],
                geometry_root=[], training_root=[]))
            self.assertIn("Power series (descending coefficient weights)", target.read_text())
            self.assertEqual(len(manifest["comparisons"][0]["sources"]), 3)

    def test_generalization_job_directories_are_exported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            import json
            for rep in exporter.ALL_REPS:
                job = root / f"gen-transfer-{rep}"
                job.mkdir()
                (job / "panelset.json").write_text(json.dumps({
                    "meta": {"representation": rep, "shape": "transfer"},
                    "panels": [panel("first")]}))
                model = job / f"exp-transfer_{rep}-{rep}-train_saddle"
                model.mkdir()
                (model / "loss.csv").write_text("iteration,total,bc,pde,supervised\n1,5,1,2,3\n2,4,1,1,3\n")
            target, manifest = exporter.build(SimpleNamespace(
                date="2026-11-06", output=root / "web", panel_data=[],
                geometry_root=[root], training_root=[]))
            self.assertEqual(len(manifest["comparisons"]), 1)
            self.assertEqual(len(manifest["comparisons"][0]["sources"]), 3)
            self.assertEqual(len(manifest["training_histories"]), 3)
            self.assertEqual(manifest["geometry_status"]["transfer"], "Matched results available")
            self.assertEqual(target.read_text().count('data-chart-group='), 1)

    def write_sweep(self, root, shared, eigenvalue_controls=None):
        """Two degrees of one geometry-style experiment, as the launcher lays a sweep out."""
        import json
        def job(folder, rep, degree, controls=None):
            path = root / folder / f"gen-transfer-{rep}"
            path.mkdir(parents=True)
            meta = {"representation": "power_series" if rep == "power_series_variation" else rep,
                    "coefficient_weighting": "descending" if rep == "power_series_variation" else "uniform",
                    "shape": "transfer", "design_sha256": f"hash-{degree}",
                    "training_controls": {"power_series_degree": degree, "adam_iterations": 10, "x_left": 0.0, "x_right": 1.0, **(controls or {})}}
            (path / "panelset.json").write_text(json.dumps({"meta": meta, "panels": [panel("first")]}))
            model = path / f"exp-transfer_{rep}-{rep}-train_saddle"
            model.mkdir()
            (model / "loss.csv").write_text("iteration,total,bc,pde,supervised\n1,5,1,2,3\n2,4,1,1,3\n")
        for degree in (20, 35):
            job(f"degree-{degree}", "power_series", degree)
            job(f"degree-{degree}", "power_series_variation", degree)
            if not shared:
                job(f"degree-{degree}", "eigenvalue", degree)
        if shared:
            job("", "eigenvalue", 20, eigenvalue_controls)
        return exporter.build(SimpleNamespace(date="2026-11-13", output=root / "web", panel_data=[],
                                              geometry_root=[root], training_root=[]))

    def test_degree_sweep_shares_one_eigenvalue_model_and_labels_each_degree(self):
        with tempfile.TemporaryDirectory() as directory:
            target, manifest = self.write_sweep(Path(directory), shared=True)
            page = target.read_text()
            self.assertEqual([(c["degree"], c["shared_eigenvalue"], len(c["sources"])) for c in manifest["comparisons"]],
                             [(20, True, 3), (35, True, 3)])
            self.assertEqual(manifest["standalone_results"], [])
            self.assertEqual({c["run_group"] for c in manifest["comparisons"]}, {Path(directory).name})  # both degrees belong to one run
            for degree in (20, 35):
                self.assertIn(f'data-degree="{degree}"', page)
                self.assertIn(f"<h2>Transfer · N = {degree}</h2>", page)
                self.assertIn(f"Power series · N = {degree} (descending coefficient weights)", page)
            # The shared model keeps the multiplier of the degree it was trained at.
            self.assertNotIn("PDE multiplier", page)  # the eigenvalue model has no degree to report
            self.assertEqual(page.count("(uniform coefficient weights), Eigenvalue, Power series · N = "), 2)
            self.assertIn("Power series (uniform coefficient weights) · N = 35", page)  # training history title
            # Each degree's history row shows the shared eigenvalue model; no row is left without one.
            self.assertEqual(page.count('class="figure-pair"'), 2)
            self.assertNotIn("No saved result", page)

    def test_degree_sweep_with_eigenvalue_at_each_degree_stays_strictly_matched(self):
        with tempfile.TemporaryDirectory() as directory:
            target, manifest = self.write_sweep(Path(directory), shared=False)
            self.assertEqual([(c["degree"], c["shared_eigenvalue"]) for c in manifest["comparisons"]], [(20, False), (35, False)])
            self.assertIn("Power series · N = 35 (uniform coefficient weights), Eigenvalue, ", target.read_text())

    def test_shared_eigenvalue_may_differ_in_degree_only(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "metadata"):
                self.write_sweep(Path(directory), shared=True, eigenvalue_controls={"adam_iterations": 11})
        left, right = sets()
        right["meta"]["design_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "metadata"):  # unchanged for ordinary pairs
            list(exporter.pair_panels(left, right))
        self.assertEqual(len(list(exporter.pair_panels(left, right, shared_eigenvalue=True))), 2)

    def test_history_preserves_actual_iterations_and_failed_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"loss.csv"
            path.write_text("iteration,total,bc,pde,supervised\n1,10,0,2,3\n100,NaN,0,1,2\n250,4,0,.5,1\n")
            h = exporter.load_training_history(path)
            self.assertEqual(list(h["iteration"]), [1, 100, 250])
            self.assertTrue(exporter.np.isnan(h["total"][1]))
            target = Path(directory)/"history"
            exporter.render_training_history(h, "power_series", "Example model", target)
            self.assertGreater(target.with_suffix(".png").stat().st_size, 1000)
            path.write_text("iteration,total,bc,pde,supervised\n100,1,0,1,0\n1,1,0,1,0\n")
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                exporter.load_training_history(path)

    def test_loss_diagnostics_are_separate_from_solution_metrics(self):
        for identity, title in (("transfer_sup", "Supervised component"),
                                ("transfer_bc", "IC component"),
                                ("transfer_pde", "PDE residual"),
                                ("component_bars", "Loss components"),
                                ("training_total", "Total loss")):
            p = panel(identity)
            p["title"] = title
            self.assertTrue(exporter.is_training_diagnostic(p))
        for identity in ("transfer_relerr", "genradius_areas", "showcase_bars", "reach-margins"):
            self.assertFalse(exporter.is_training_diagnostic(panel(identity)))

    def test_diagnostic_can_render_one_representation_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/"diagnostic"
            exporter.render_pair((panel("transfer_sup"),), target, labels=("Power series",))
            self.assertGreater(target.with_suffix(".png").stat().st_size, 1000)

    def test_pair_by_id_despite_reordered_json(self):
        left, right = sets()
        right["panels"].reverse()
        pairs = list(exporter.pair_panels(left, right))
        self.assertEqual([(a["id"], b["id"]) for a, b in pairs], [("first", "first"), ("second", "second")])

    def test_rejects_mismatched_controls_and_coordinates(self):
        left, right = sets()
        right["meta"]["design_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "metadata"):
            list(exporter.pair_panels(left, right))
        right["meta"]["design_sha256"] = "same"
        right["panels"][0]["data"]["series"][0]["x"] = [0, 2]
        with self.assertRaisesRegex(ValueError, "sample points"):
            list(exporter.pair_panels(left, right))

    def test_malformed_saved_curve_is_not_interpolated_or_fabricated(self):
        p = panel("bad")
        p["data"]["series"][0]["y"] = [1]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "2 x coordinates but 1 y"):
                exporter.render_pair((p, copy.deepcopy(p)), Path(directory)/"bad")
            self.assertFalse(list(Path(directory).iterdir()))

    def test_renders_downloadable_figures_with_zero_log_data(self):
        p = panel("zero")
        p["opts"]["log_y"] = True
        p["data"]["series"][0]["y"] = [0, 0]
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/"zero"
            exporter.render_pair((p, copy.deepcopy(p)), target)
            self.assertGreater(target.with_suffix(".png").stat().st_size, 1000)
            self.assertTrue(target.with_suffix(".pdf").read_bytes().startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
