#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26"]
# ///
"""Export saved Julia PanelSets to a portable, dated HTML study and PNG/PDF figures.

uv run scripts/charts/export_dual_study.py --geometry-root results/geometry
No training or checkpoint reinterpretation is performed by this exporter.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
from string import Template

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pinns-study-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/pinns-study-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
UI_DIR = Path(__file__).with_name("ui")


def export_browser_assets(output):
    destination = output / "ui"
    destination.mkdir(parents=True, exist_ok=True)
    for source in (UI_DIR / "study.css", UI_DIR / "dist/study.js"):
        if not source.is_file():
            raise FileNotFoundError(f"Missing browser asset {source}; run bun install --frozen-lockfile and bun run build.")
        shutil.copyfile(source, destination / source.name)

REPS = ("power_series", "eigenvalue")
LABELS = ("Power series (uniform coefficient weights)", "Eigenvalue")
ALL_REPS = (*REPS, "power_series_variation")
ALL_LABELS = (*LABELS, "Power series (descending coefficient weights)")
EXPERIMENTS = {
    "transfer": "Measure transfer between training and test ODE families.",
    "extrapolate": "Measure solution error on expanding shells beyond each training region.",
    "range": "Measure cross-family transfer as evaluation distance increases.",
    "showcase": "Compare solution curves and errors across six scenarios.",
    "gen_radius": "Train on a disk and measure generalization across the parameter plane.",
    "gen_radius_family": "Train per family and measure error maps and generalization area.",
    "family_disks": "Train on small family patches; measure plane error, radial extrapolation, and reach beyond the patch.",
    "spiral_transfer": "Train on the two spiral patches; measure transfer to the other ODE families.",
    "pair_transfer": "Compare training on paired spiral patches with training on paired node patches.",
    "parabola_segment": "Train on a segment of the repeated-root parabola; evaluate continuation along it and across the plane.",
    "parabola_slide": "Move a training window along the parabola; measure inward and outward generalization reach.",
    "parabola_curves": "Compare solution-error curves along the parabola for different training-window locations.",
    "parabola_bias": "Measure the difference between right-endpoint and left-endpoint errors as the training window moves.",
    "axis_transfer": "Train on patches along one coordinate axis; measure transfer to the other axis and the plane.",
    "axis_sweep": "Sweep patch centers along both axes; compare errors and reach as the training location changes.",
}
SECTIONS = {
    "shared_extrapolate": ("Extrapolation", "Train within a region, then measure solution error farther from the training data."),
    "shared_genradius_disk": ("Disk generalization", "Train inside a disk and map solution error across the trace–determinant plane."),
    "shared_genradius_family": ("Family generalization", "Train on each ODE family, map its solution error, and measure the area below 10% relative error."),
    "shared_range": ("Transfer across distance", "Measure transfer to other ODE families as the evaluation distance increases."),
    "shared_showcase": ("Solution examples", "Compare predicted solutions on training, held-out, and out-of-range equations."),
    "shared_transfer": ("Family transfer", "Train on one ODE family and test on each of the six families."),
}


def read(path):
    return json.loads(path.read_text())


DEGREE_FOLDER = re.compile(r"degree-(\d+)")


def folder_degree(path):
    """Power-series degree of a result saved inside a degree-sweep folder, else None."""
    for part in reversed(Path(path).parts):
        match = DEGREE_FOLDER.fullmatch(part)
        if match:
            return int(match.group(1))
    return None


def comparison_labels(degree):
    """Column labels. Only the power series has a degree; the eigenvalue model has no coefficients."""
    if degree is None:
        return ALL_LABELS
    return (f"Power series · N = {degree} (uniform coefficient weights)", "Eigenvalue",
            f"Power series · N = {degree} (descending coefficient weights)")


def slug(value):
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-")


def esc(value):
    return html.escape(str(value), quote=True)


def load_training_history(path):
    fields = ("iteration", "total", "pde", "bc", "supervised")
    with path.open() as stream:
        reader = csv.DictReader(stream)
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError(f"Missing loss columns: {path}")
        fields = fields + tuple(k for k in ("weighted_pde", "weighted_bc", "weighted_supervised") if k in reader.fieldnames)
        rows = [[float(row[k]) for k in fields] for row in reader if row.get("iteration", "").strip()]
    if not rows:
        raise ValueError(f"Empty training history: {path}")
    history = dict(zip(fields, np.asarray(rows, dtype=float).T))
    if all(k in history for k in ("weighted_pde", "weighted_supervised")):
        # Histories written before the initial-condition term joined the objective have no weighted_bc column.
        contributions = sum(history[k] for k in ("weighted_pde", "weighted_bc", "weighted_supervised") if k in history)
        finite = np.isfinite(history["total"]) & np.isfinite(contributions)
        if not np.allclose(history["total"][finite], contributions[finite], rtol=1e-5, atol=1e-8):
            raise ValueError(f"Weighted contributions do not match total: {path}")
    iterations = history["iteration"]
    if not np.all(np.isfinite(iterations)) or np.any(np.diff(iterations) <= 0):
        raise ValueError(f"Iterations must be finite and strictly increasing: {path}")
    return history


def render_training_history(history, rep, title, destination):
    """Separate weighted objectives from diagnostics; retain legacy histories without guessing weights."""
    weighted = all(k in history for k in ("weighted_pde", "weighted_supervised"))
    fig, axes = plt.subplots(2 if weighted else 1, 1, figsize=(12, 9 if weighted else 5.5), layout="constrained", squeeze=False)
    ax = axes[-1, 0]
    if weighted:
        objective = axes[0, 0]
        for key, label in (("total", "Total objective"), ("weighted_pde", "Weighted PDE contribution"), ("weighted_bc", "Weighted initial-condition contribution"), ("weighted_supervised", "Weighted supervision contribution")):
            if key in history:
                objective.plot(history["iteration"], history[key], label=label)
        objective.set(title=title + " · optimized objective", xlabel="Training iteration", ylabel="Weighted loss")
        objective.set_yscale("symlog", linthresh=1e-8)
        objective.legend(); objective.grid(alpha=.2)
    supervised = "Coefficient supervision (raw)" if rep != "eigenvalue" else "Solution supervision (raw)"
    if rep == "power_series_variation":
        supervised = "Coefficient supervision (descending weights)"
    labels = {"total": "Total objective (weighted)", "pde": "PDE residual (raw)",
              "bc": "Initial conditions (raw)" if "weighted_bc" in history else "Initial conditions (diagnostic)", "supervised": supervised}
    if weighted:
        labels.pop("total")
    colors = {"total": "#24313a", "pde": "#245b91", "bc": "#b45309", "supervised": "#15803d"}
    losses = np.concatenate([history[key] for key in labels])
    finite = losses[np.isfinite(losses)]
    positive = finite[finite > 0]
    if len(positive) and np.all(finite > 0):
        ax.set_yscale("log")
    elif len(positive):
        ax.set_yscale("symlog", linthresh=float(positive.min()))
    for key, label in labels.items():
        y = np.where(np.isfinite(history[key]), history[key], np.nan)
        ax.plot(history["iteration"], y, label=label, color=colors[key],
                linewidth=2 if key == "total" else 1.3,
                linestyle="--" if key == "bc" else "-", marker="o", markersize=2)
    ax.set(title=title + (" · raw diagnostics" if weighted else " · legacy history (weights unavailable)"), xlabel="Training iteration", ylabel="Logged loss")
    ax.grid(alpha=.2)
    ax.legend(fontsize=9)
    notes = []
    if len(history["iteration"]) == 1:
        notes.append("Only one logged sample; no convergence history")
    if np.any(~np.isfinite(losses)):
        notes.append(f"{int(np.sum(~np.isfinite(losses)))} nonfinite values shown as gaps")
    if notes:
        fig.supxlabel(" · ".join(notes), fontsize=9)
    for extension in ("png", "pdf"):
        fig.savefig(destination.with_suffix("."+extension), dpi=150)
    plt.close(fig)


def paired_figure_row(key, label, figures):
    cells = []
    for rep, name in zip(ALL_REPS, ALL_LABELS):
        cells.append(figures.get(rep, f'<figure><h3>{name}</h3><p>No saved result for this model.</p></figure>'))
    return f'<div class="figure-pair" data-chart-group="{esc(key)}" data-chart-label="{esc(label)}">{"".join(cells)}</div>'


def training_section(roots, assets, output):
    entries, figures, seen = [], {}, set()
    for root in roots:
        for path in sorted(root.rglob("loss.csv"), key=lambda p: (str(p.parent.parent), ALL_REPS.index(p.parent.name) if p.parent.name in ALL_REPS else 0)):
            if path.resolve() in seen:
                continue
            rep = next((r for r in sorted(ALL_REPS, key=len, reverse=True)
                        if any(part == r or (part.startswith("gen-") and part.endswith("-"+r)) for part in path.parts)), None)
            if rep is None:
                continue
            seen.add(path.resolve())
            history = load_training_history(path)
            identity = path.parent.relative_to(root).as_posix()
            label = ALL_LABELS[ALL_REPS.index(rep)]
            model_parts = path.parent.relative_to(root).parts
            model_name = '/'.join(model_parts[-3:-1] if 'family' in model_parts else model_parts[-2:-1])
            if model_parts[-1] not in ALL_REPS and len(model_parts)>=3:
                model_name = '/'.join((model_parts[-3],model_parts[-1]))
            degree = folder_degree(path.parent.relative_to(root))
            if degree is not None:
                label = f"{label} · N = {degree}"
            title = f"{label} · {model_name.replace('_', ' ')}"
            name = f"training-{len(entries)+1:02d}-{slug(identity)}"
            render_training_history(history, rep, title, assets/name)
            shutil.copyfile(path, assets/(name+".csv"))
            relative = (assets/name).relative_to(output).as_posix()
            entry = {"source": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "representation": rep, "samples": len(history["iteration"]),
                     "first_iteration": float(history["iteration"][0]), "last_iteration": float(history["iteration"][-1]),
                     "figure": relative+".png", "data": relative+".csv"}
            approximation_path = path.parent / "approximation.json"
            if approximation_path.exists():
                entry["approximation"] = read(approximation_path)
            entries.append(entry)
            # A descending-weight job nests folders named for its representation, power_series,
            # so every variant name is neutralised, longest first, to align the three models.
            group_key = '/'.join(re.sub('|'.join(sorted(ALL_REPS, key=len, reverse=True)), 'representation', part)
                                 for part in path.parent.resolve().parts)
            group = figures.setdefault(group_key, {"label": f'{model_name.replace("_", " ")} · {identity.rsplit("/", 1)[0]}', "figures": {}})
            group["figures"][rep] = f'<figure><h3>{esc(title)}</h3><p class="facts">{entry["samples"]} logged samples · iterations {entry["first_iteration"]:g}–{entry["last_iteration"]:g}<br>Run: {esc(identity)}</p><a href="{relative}.png"><img loading="lazy" src="{relative}.png" alt="{esc(title)}: total, PDE, initial-condition and supervised losses over iterations"></a><figcaption><a href="{relative}.pdf">PDF</a> · <a href="{relative}.png">PNG</a> · <a href="{relative}.csv">Loss CSV</a></figcaption></figure>'
            if "approximation" in entry:
                evidence = entry["approximation"]
                degree = evidence.get("degree")  # absent for eigenvalue models, which have no series degree
                learned = evidence["learned_solution_error"]
                learned_label = f"{learned:.5g}" if learned is not None and np.isfinite(learned) else "unavailable (nonfinite)"
                truncation = evidence.get("truncation_error")
                caption = f'Analytic solution reference · {esc(evidence["evaluation_domain"])}{f" · N={degree}" if degree is not None else ""} · x ∈ [{evidence["x_left"]}, {evidence["x_right"]}] · {evidence["num_points"]} points. Learned error: {learned_label}.'
                if truncation is not None:
                    caption += f' True-coefficient truncation error: {truncation:.5g}. These errors are not additive.'
                group["figures"][rep] += f'<p class="facts">{caption}</p>'
    if not entries:
        return '', entries
    # In a degree sweep the eigenvalue model trained once belongs in every degree's row.
    borrowed = set()
    for key, group in figures.items():
        shared_key = re.sub(r"/degree-\d+(?=/)", "", key)
        shared = figures.get(shared_key, {}).get("figures", {})
        if shared_key != key and "eigenvalue" not in group["figures"] and "eigenvalue" in shared:
            group["figures"]["eigenvalue"] = shared["eigenvalue"]
            borrowed.add(shared_key)
    figures = {key: group for key, group in figures.items() if key not in borrowed or set(group["figures"]) != {"eigenvalue"}}
    section = '<section id="training-history"><h2>Training histories</h2><p>Each new history separates the optimized objective (total and weighted contributions) from raw diagnostic terms. Legacy histories retain their recorded total and raw terms without guessing weights. Curves use their own model’s scale, with no smoothing.</p><p>The total is weighted; the raw components need not sum to it. Histories that show a weighted initial-condition contribution were trained on that term; in earlier histories it is a diagnostic outside the objective. Supervision measures coefficient error for power series and solution error for eigenvalue models.</p><p class="facts">Check the run identity before relating a history to an evaluation map. The last logged iteration is not a claim of convergence.</p>'
    return section+''.join(paired_figure_row(key, group['label'], group['figures']) for key, group in figures.items())+'</section>', entries


def without_degree(meta):
    """Metadata with the power-series degree, and the fingerprint that folds it in, removed."""
    reduced = {key: value for key, value in meta.items() if key != "design_sha256"}
    if isinstance(reduced.get("training_controls"), dict):
        reduced["training_controls"] = {key: value for key, value in reduced["training_controls"].items() if key != "power_series_degree"}
    return reduced


def pair_panels(left, right, shared_eigenvalue=False):
    """Match by identity, never by incidental JSON ordering; reject changed designs.

    An eigenvalue model shared across a degree sweep may differ from the power series in
    degree alone; every other recorded control and every coordinate must still agree.
    """
    lm, rm = left["meta"], right["meta"]
    if shared_eigenvalue:
        lm, rm = without_degree(lm), without_degree(rm)
    if lm.get("representation") != "power_series" or not (rm.get("representation") in ALL_REPS[1:] or (rm.get("representation") == "power_series" and rm.get("coefficient_weighting") == "descending")):
        raise ValueError("Expected power_series on the left and eigenvalue on the right")
    for key in set(lm) | set(rm):
        if key not in ("representation", "coefficient_weighting") and lm.get(key) != rm.get(key):
            raise ValueError(f"Different experiment metadata: {key}")
    maps = [{p["id"]: p for p in s["panels"]} for s in (left, right)]
    if any(len(m) != len(s["panels"]) for m, s in zip(maps, (left, right))):
        raise ValueError("Duplicate panel IDs")
    if maps[0].keys() != maps[1].keys():
        raise ValueError("Representations have different panel IDs")
    for key, p in maps[0].items():
        q = maps[1][key]
        for field in ("kind", "xlabel", "ylabel"):
            if p.get(field) != q.get(field):
                raise ValueError(f"Different {field} in {key}")
        for field in ("categories", "row_labels", "col_labels", "x_values", "y_values", "training_patch"):
            if p["data"].get(field) != q["data"].get(field):
                raise ValueError(f"Different coordinates in {key}: {field}")
        for field in ("log_color", "log_y", "log_x", "floor_val", "yflip", "horizontal_lines", "vertical_lines"):
            if p.get("opts", {}).get(field) != q.get("opts", {}).get(field):
                raise ValueError(f"Different scale convention in {key}: {field}")
        if p["kind"] in ("lines", "scatter", "grouped_bar"):
            if [s["name"] for s in p["data"]["series"]] != [s["name"] for s in q["data"]["series"]]:
                raise ValueError(f"Different series in {key}")
            if p["kind"] != "grouped_bar" and [s["x"] for s in p["data"]["series"]] != [s["x"] for s in q["data"]["series"]]:
                raise ValueError(f"Different sample points in {key}")
        yield p, q


def values(panel):
    data, opts = panel["data"], panel.get("opts", {})
    if panel["kind"] == "heatmap":
        a = np.asarray(data["matrix"], dtype=float)
        return np.log10(np.maximum(a, opts.get("floor_val", 1e-20))) if opts.get("log_color") else a
    key = "values" if panel["kind"] == "grouped_bar" else "y"
    return np.concatenate([np.asarray(s[key], dtype=float) for s in data["series"]])


CONTOUR_STEPS = (1, 2, 5)  # decades, plus 2× and 5× each decade as thinner lines
MAX_CONTOURS = 18
FAILED_POINT_CAP = 1e6  # Matches plot_nonfinite_cap in saved geometry panels.


def is_decade(value):
    return np.isclose(np.log10(value), round(np.log10(value)))


def fixed_levels(surfaces, log_color, skip=()):
    """Fixed error levels shared by every panel of one figure.

    The levels are 1, 2 and 5 × 10^k. Those inside the figure's shared error range are
    drawn; if more than MAX_CONTOURS qualify, only whole decades are kept, then every other
    decade. Failed points and values in `skip` (the thick tolerance lines) are left out.
    Returns raw error values, ascending.
    """
    raw = np.concatenate([np.ravel(10.0**z if log_color else z) for z in surfaces])
    finite = raw[np.isfinite(raw) & (raw > 0) & (raw < FAILED_POINT_CAP)]
    if finite.size == 0 or finite.min() == finite.max():
        return []
    lo, hi = float(finite.min()), float(finite.max())
    decades = range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
    ladder = [(step, k) for k in decades for step in CONTOUR_STEPS if lo < step * 10.0**k < hi]
    if len(ladder) > MAX_CONTOURS:
        ladder = [(step, k) for step, k in ladder if step == 1]
    while len(ladder) > MAX_CONTOURS:
        ladder = ladder[::2]
    values = [float(f"{step}e{k}") for step, k in ladder]
    return [v for v in values if not any(np.isclose(v, t) for t in skip)]


def is_training_diagnostic(panel):
    """Raw optimization components do not establish comparative accuracy."""
    text = " ".join(str(panel.get(key, "")) for key in ("id", "title", "ylabel")).lower()
    return any(word in text for word in ("loss", "residual", "supervised", "component")) or panel["id"] in ("transfer_pde", "transfer_bc", "transfer_sup")


def render_pair(pair, destination, labels=LABELS):
    for panel in pair:
        if panel["kind"] in ("lines", "scatter"):
            for series in panel["data"]["series"]:
                if len(series["x"]) != len(series["y"]):
                    raise ValueError(f"Saved series {series['name']!r} has {len(series['x'])} x coordinates but {len(series['y'])} y values; regenerate this source panel")
    fig, axes = plt.subplots(1, len(pair), figsize=(7.5*len(pair), 5.8), layout="constrained", squeeze=False)
    axes = axes.ravel()
    guides = [float(line["value"]) for p in pair for line in p.get("opts", {}).get("horizontal_lines", [])]
    all_values = np.concatenate([values(p).ravel() for p in pair]+[np.asarray(guides)])
    finite = all_values[np.isfinite(all_values)]
    if pair[0].get("opts", {}).get("log_y"):
        finite = finite[finite > 0]
    lo, hi = (float(finite.min()), float(finite.max())) if len(finite) else (0., 1.)
    if lo == hi:
        lo, hi = (lo / 2, hi * 2) if lo > 0 else (-.5, .5)
    is_area = pair[0]["id"] in ("genradius_areas", "geometry-areas", "outside-patch-area")
    # One set of contour levels for the whole figure, so equal lines mean equal error in every panel.
    heatmaps = [p for p in pair if p["kind"] == "heatmap" and p.get("opts", {}).get("contour_levels")]
    fixed = fixed_levels([values(p) for p in heatmaps], heatmaps[0]["opts"].get("log_color"),
                         skip=heatmaps[0]["opts"]["contour_levels"]) if heatmaps else []
    use_log = pair[0].get("opts", {}).get("log_y") and len(finite) > 0 and not is_area
    for ax, panel, label in zip(axes, pair, labels):
        data, opts, kind = panel["data"], panel.get("opts", {}), panel["kind"]
        ax.set_title(label, loc="left", weight="bold")
        ax.set_xlabel(panel.get("xlabel", ""))
        ax.set_ylabel(panel.get("ylabel", ""))
        if kind == "heatmap":
            z = values(panel)
            xs, ys = data.get("x_values"), data.get("y_values")
            # Older plane panels store their coordinates as numeric tick labels.
            if xs is None and ys is None and (panel.get("xlabel"), panel.get("ylabel")) == ("τ", "Δ"):
                xs = [float(x) for x in data["col_labels"]]
                ys = [float(y) for y in data["row_labels"]]
            numeric = xs is not None and ys is not None
            xs = xs if numeric else np.arange(z.shape[1])
            ys = ys if numeric else np.arange(z.shape[0])
            hm = ax.pcolormesh(xs, ys, np.ma.masked_invalid(z), cmap="viridis", vmin=lo, vmax=hi, shading="nearest", rasterized=True)
            fig.colorbar(hm, ax=ax, label=opts.get("colorbar_label", "log10 relative L2"))
            if numeric:
                ax.set_aspect("equal")
                t = np.linspace(min(xs), max(xs), 400)
                ax.plot(t, t*t/4, color="black", linewidth=.8, linestyle="--", label="Δ = τ²/4")
                ax.set_ylim(min(ys), max(ys))
                if fixed and opts.get("contour_levels"):
                    # Decades are the main lines; 2× and 5× steps are thinner and fainter.
                    for decade in (True, False):
                        chosen = [v for v in fixed if is_decade(v) == decade]
                        if not chosen:
                            continue
                        drawn = [np.log10(v) if opts.get("log_color") else v for v in chosen]
                        contours = ax.contour(xs, ys, z, levels=drawn, colors="white", linestyles="solid",
                                              linewidths=.8 if decade else .4, alpha=.85 if decade else .55)
                        ax.clabel(contours, fmt={c: f"{v:g}" for c, v in zip(drawn, chosen)}, fontsize=7 if decade else 5.5)
                for level in opts.get("contour_levels") or []:
                    c = np.log10(max(level, opts.get("floor_val", 1e-20))) if opts.get("log_color") else level
                    if np.nanmin(z) < c < np.nanmax(z):
                        contours = ax.contour(xs, ys, z, levels=[c], colors="white", linewidths=1)
                        ax.clabel(contours, fmt={c: f"ε={level:g}"}, fontsize=8)
                patch = data.get("training_patch")
                if patch:
                    points = np.asarray(patch["points"])
                    ax.scatter(points[:, 0], points[:, 1], s=9, facecolors="white", edgecolors="black", linewidths=.3, label="training equations", zorder=4)
                    if patch["kind"] == "disk":
                        ax.add_patch(plt.Circle(patch["center"], patch["radius"], fill=False, edgecolor="#dc2626", linewidth=1.5, label="training disk", zorder=5))
                    elif patch["kind"] == "segment":
                        cx, cy = patch["center"]
                        ax.plot([cx, cx], [cy-patch["radius"], cy+patch["radius"]], color="#dc2626", linewidth=2, label="training segment", zorder=5)
                    ax.legend(fontsize=7, loc="lower left")
                    ax.set_xlim(min(xs), max(xs))
                    ax.set_ylim(min(ys), max(ys))
            else:
                ax.set_xticks(xs, data["col_labels"], rotation=35, ha="right", fontsize=8)
                ax.set_yticks(ys, data["row_labels"], fontsize=8)
                if opts.get("yflip", True):
                    ax.invert_yaxis()
                if opts.get("annotate"):
                    for j, row in enumerate(data["matrix"]):
                        for i, value in enumerate(row):
                            ax.text(i, j, f"{value:.2g}" if value is not None else "failed", ha="center", va="center", fontsize=7, color="white" if z[j, i] < (lo+hi)/2 else "black")
        elif kind in ("lines", "scatter", "grouped_bar"):
            for i, series in enumerate(data["series"]):
                if kind == "grouped_bar":
                    width = .8 / len(data["series"])
                    x = np.arange(len(data["categories"])) + (i-(len(data["series"])-1)/2)*width
                    bars = ax.bar(x, series["values"], width=width, label=series["name"])
                    if is_area or opts.get("show_values"):
                        ax.bar_label(bars, fmt="%.3g", padding=4, fontsize=9)
                        ax.scatter(x, series["values"], s=18, color="#245b91", zorder=3)
                elif kind == "scatter":
                    ax.scatter(series["x"], series["y"], s=8, label=series["name"])
                else:
                    ax.plot(series["x"], series["y"], linewidth=1.5, label=series["name"])
                    if data.get("censored") is not None:
                        mask = np.asarray(data["censored"], dtype=bool)
                        ax.scatter(np.asarray(series["x"])[mask], np.asarray(series["y"])[mask], marker="^", color="#b45309", s=24, label="accurate at search cap")
            if kind == "grouped_bar":
                ax.set_xticks(np.arange(len(data["categories"])), data["categories"], rotation=35, ha="right", fontsize=8)
            if use_log:
                ax.set_yscale("log")
                ax.set_ylim(max(lo/1.2, np.finfo(float).tiny), hi*1.2)
            else:
                lower = min(0., lo) if kind == "grouped_bar" else lo
                pad = max((hi-lower)*.05, 1e-9)
                ax.set_ylim(lower-pad, hi+pad)
                if is_area:
                    ax.set_ylim(0, max(1., hi*1.2))
                    if not np.any(np.asarray(data["series"][0]["values"]) > 0):
                        ax.text(.5, .65, "No sampled point meets the error threshold", transform=ax.transAxes, ha="center", fontsize=10)
                elif opts.get("log_y"):
                    ax.text(.02, .97, "No positive values; linear scale shown", transform=ax.transAxes, va="top", fontsize=8)
            if opts.get("log_x"):
                ax.set_xscale("log")
            for line in opts.get("horizontal_lines", []):
                ax.axhline(line["value"], color="#b45309", linestyle="--", linewidth=1, label=line["label"])
            for line in opts.get("vertical_lines", []):
                ax.axvline(line["value"], color="#475569", linestyle=":", linewidth=1.5, label=line["label"])
            ax.grid(alpha=.2)
            ax.legend(fontsize=7, loc="best")
        else:
            raise ValueError(f"Unsupported panel kind: {kind}")
    for extension in ("png", "pdf"):
        fig.savefig(destination.with_suffix("."+extension), dpi=150)
    plt.close(fig)


def caption(panel):
    note = ""
    if panel["kind"] == "heatmap" and panel.get("opts", {}).get("contour_levels"):
        note = " White lines mark fixed error levels, the same in every panel: decades (0.01, 0.001, …) as the main lines, 2× and 5× each decade as fainter ones. Where the error stops falling, the lines stop. The thick line is the tolerance."
    if panel.get("opts", {}).get("caption"):
        return panel["opts"]["caption"]+note
    identity = panel["id"]
    if identity == "genradius_areas":
        return "Estimated area with relative solution error below ε = 0.1 (10%). Zero means no sampled point meets this threshold; it does not mean missing data."
    if "sup" in identity or "component" in identity:
        return "Training diagnostics. Supervision is in coefficient space for power series and solution space for eigenvalue models; these component magnitudes are not equivalent accuracy metrics."
    if panel["kind"] == "heatmap":
        return "Both panels share one color scale. Contours appear only where their threshold crosses the saved data. Grid resolution is the saved evaluation resolution."+note
    return "Matching measurements with shared vertical limits. Raw saved values are preserved; changing the display does not retrain either model."




def build(args):
    date = dt.date.fromisoformat(args.date).isoformat()
    stem = f"dual-representation-{date}"
    output = args.output.resolve()
    assets = output / "figures" / stem
    assets.mkdir(parents=True, exist_ok=True)
    pairs = []
    for directory in args.panel_data:
        for path in sorted(directory.glob("*_power_series.json")):
            other = path.with_name(path.name.replace("_power_series.json", "_eigenvalue.json"))
            if other.exists():
                pairs.append((path.stem.removesuffix("_power_series"), path, other, False, None, False))
    for directory in args.geometry_root:
        for path in sorted(directory.rglob("power_series/panelset.json")):
            other = path.parent.parent / "eigenvalue" / "panelset.json"
            if other.exists():
                pairs.append((path.parent.parent.name, path, other, True, None, False))
        # The five diagnostic suites (including both radius modes) use gen-* job directories.
        # A degree sweep nests them in degree-N folders; its eigenvalue model sits beside the
        # power series (trained at each degree) or one level up (trained once and shared).
        found = []
        for path in directory.rglob("gen-*-power_series/panelset.json"):
            name = path.parent.name.removeprefix("gen-").removesuffix("-power_series")
            degree = folder_degree(path.parent.parent.name)
            other = path.parent.parent / f"gen-{name}-eigenvalue" / "panelset.json"
            shared = False
            if not other.exists() and degree is not None:
                other = path.parent.parent.parent / f"gen-{name}-eigenvalue" / "panelset.json"
                shared = True
            if other.exists():
                found.append((name, path, other, read(path)["meta"].get("mode") == "matched_training", degree, shared))
        pairs.extend(sorted(found, key=lambda pair: (pair[1].parent.parent.parent if pair[4] is not None else pair[1].parent.parent, pair[0], pair[4] or 0)))
    manifest = {"date": date, "source_commit": "bb2a102a", "comparisons": [], "geometry_status": {}}
    sections, counts, seen = [], {}, set()
    diagnostics = {}
    consumed_panelsets = set()
    for number, (name, left_path, right_path, geometry, degree, shared) in enumerate(pairs, 1):
        identity = (left_path.resolve(), right_path.resolve())
        if identity in seen:
            continue
        seen.add(identity)
        left, right = read(left_path), read(right_path)
        panels = list(pair_panels(left, right, shared_eigenvalue=shared))
        job_layout = left_path.name == "panelset.json" and left_path.parent.name.startswith("gen-")
        variation_path = (left_path.parent.parent / "power_series_variation" / "panelset.json" if geometry
                          else left_path.with_name(left_path.name.replace("_power_series.json", "_power_series_variation.json")))
        if job_layout:
            variation_path = left_path.parent.parent / f"gen-{name}-power_series_variation" / "panelset.json"
        source_paths = [left_path, right_path]
        labels = comparison_labels(degree)
        comparison_reps, column_labels = REPS, labels[:2]
        if variation_path.exists():
            variation_pairs = list(pair_panels(left, read(variation_path)))
            panels = [(*pair, weighted[1]) for pair, weighted in zip(panels, variation_pairs)]
            source_paths.append(variation_path)
            comparison_reps, column_labels = ALL_REPS, labels
        consumed_panelsets.update(hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths)
        tag = f"{number:02d}-{slug(name)}" + (f"-N{degree}" if degree is not None else "")
        meta = left["meta"]
        if geometry and meta.get("mode") == "matched_training" and not meta.get("design_sha256"):
            raise ValueError(f"Missing matched-training design fingerprint: {left_path}")
        experiment = meta.get("experiment", name if job_layout else None)
        mode = meta.get("mode", "archived results; matching controls not recorded")
        if geometry or job_layout:
            counts.setdefault(experiment, []).append("matched_training" if job_layout else mode)
        anchor = left_path.parent.parent if degree is not None else left_path.parent  # skip the degree folder
        run_group = anchor.parent.parent.name if geometry else anchor.parent.name if job_layout else "Earlier saved experiments"
        entry = {"name": name, "run_group": run_group, "degree": degree, "shared_eigenvalue": shared, "mode": mode, "metadata": meta, "sources": [], "figures": [], "training_diagnostics": [], "unavailable_figures": []}
        source_links = []
        for rep, path in zip(comparison_reps, source_paths):
            target = assets / f"{tag}-{rep}.json"
            shutil.copyfile(path, target)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            entry["sources"].append({"path": str(path.resolve()), "sha256": digest})
            source_links.append(f'<a href="{target.relative_to(output).as_posix()}">{rep} data</a>')
        section_title, description = SECTIONS.get(name, (name.replace("_", " ").capitalize(), EXPERIMENTS.get(experiment, "Compare both representations on the same experiment.")))
        degree_attribute = ""
        if degree is not None:
            section_title = f"{section_title} · N = {degree}"
            degree_attribute = f' data-degree="{degree}"'
        body = [f'<section id="{tag}" data-run-group="{esc(run_group)}"{degree_attribute}><h2>{esc(section_title)}</h2>', f'<p>{esc(description)}</p>']
        if degree is not None:
            note = f"Power series of degree N = {degree} ({degree+1} coefficients)."
            if shared:
                note += " The eigenvalue model has no series degree; one model serves every degree of the sweep."
            body.append(f'<p class="facts">{esc(note)}</p>')
        if "training_controls" in meta:
            controls = meta["training_controls"]
            body.append(f'<p class="facts">N = {int(controls["power_series_degree"])} · {int(controls["adam_iterations"]):,} Adam iterations · analytic evaluation on [{controls["x_left"]:g}, {controls["x_right"]:g}]</p>')
        if meta.get("fixture"):
            body.append(f'<p class="status">{esc(meta["fixture"])}</p>')
        if "Ng" in meta:
            body.append(f'<p class="facts">Evaluation grid: {int(meta["Ng"])} × {int(meta["Ng"])} equations. Grid density is separate from training quality.</p>')
        body.append(f'<details><summary>Data and settings</summary><p>{esc(mode)} · {" · ".join(source_links)}</p><pre>{esc(json.dumps(meta, indent=2))}</pre></details>')
        for index, pair in enumerate(panels, 1):
            filename = f"{tag}-{index:02d}-{slug(pair[0]['id'])}"
            if any(is_training_diagnostic(p) for p in pair):
                for rep, label, panel in zip(comparison_reps, column_labels, pair):
                    diagnostic_name = f"{filename}-{rep}-diagnostic"
                    render_pair((panel,), assets / diagnostic_name, labels=(label+" · training diagnostic",))
                    relative = (assets / diagnostic_name).relative_to(output).as_posix()
                    title = panel["title"].replace(f" ({rep})", "")
                    group = diagnostics.setdefault(filename, {"label": f"{section_title} · {title}", "figures": {}})
                    group["figures"][rep] = f'<figure><h3>{esc(label)} · {esc(title)}</h3><a href="{relative}.png"><img loading="lazy" src="{relative}.png" alt="{esc(label)} training diagnostic: {esc(title)}"></a><figcaption>Within-model diagnostic; independently scaled. <a href="{relative}.pdf">PDF</a> · <a href="{relative}.png">PNG</a></figcaption></figure>'
                    entry["training_diagnostics"].append({"representation": rep, "figure": relative+".png", "scale": "independent"})
                continue
            try:
                render_pair(pair, assets / filename, labels=column_labels)
            except ValueError as error:
                entry["unavailable_figures"].append({"id": pair[0]["id"], "reason": str(error)})
                body.append(f'<div class="status"><h3>{esc(pair[0]["title"])}</h3><p>Figure unavailable: {esc(error)}.</p></div>')
                continue
            relative = (assets / filename).relative_to(output).as_posix()
            title = pair[0]["title"].replace(" (power_series)", "")
            body.append(f'<figure data-chart-id="{esc(pair[0]["id"])}"><h3>{esc(title)}</h3><a href="{relative}.png"><img loading="lazy" src="{relative}.png" alt="{esc(title)}: {esc(", ".join(column_labels))}"></a><figcaption>{esc(caption(pair[0]))} <a href="{relative}.pdf">PDF</a> · <a href="{relative}.png">PNG</a></figcaption></figure>')
            entry["figures"].append(relative+".png")
        body.append("</section>")
        sections.append((tag, section_title, "".join(body)))
        manifest["comparisons"].append(entry)
    manifest["standalone_results"] = []
    for directory in args.geometry_root:
        for path in sorted(directory.rglob("panelset.json")):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in consumed_panelsets:
                continue
            consumed_panelsets.add(digest)
            saved = read(path)
            meta = saved.get("meta", {})
            rep = meta.get("representation", "unknown")
            weighting = meta.get("coefficient_weighting", "descending" if rep == "power_series_variation" else "uniform")
            label = f"{rep} · {weighting}"
            tag = f"standalone-{len(manifest['standalone_results'])+1}"
            body = [f'<section id="{tag}"><h2>{esc(label)}</h2><p>Individual result · {esc(path.parent.relative_to(directory))}</p>']
            figures = []
            for i, panel in enumerate(saved["panels"]):
                filename = f"{tag}-{i}"
                render_pair((panel,), assets/filename, labels=(label,))
                relative = (assets/filename).relative_to(output).as_posix()
                body.append(f'<figure><h3>{esc(panel["title"])}</h3><img loading="lazy" src="{relative}.png" alt="{esc(panel["title"])}"><figcaption>{esc(caption(panel))}</figcaption></figure>')
                figures.append(relative+".png")
            body.append('</section>')
            sections.append((tag, label, ''.join(body)))
            manifest["standalone_results"].append({"source": str(path), "metadata": meta, "figures": figures})
    rows = []
    for name, description in EXPERIMENTS.items():
        modes = counts.get(name, [])
        status = "Matched results available" if "matched_training" in modes else "Frozen probes only" if modes else "Results not found"
        manifest["geometry_status"][name] = status
        rows.append(f'<tr><th scope="row">{esc(name.replace("_", " ").capitalize())}</th><td>{esc(description)}</td></tr>')
    total = sum(len(c["figures"]) for c in manifest["comparisons"] + manifest["standalone_results"])
    completed = sum(s == "Matched results available" for s in manifest["geometry_status"].values())
    manifest_path = assets / "manifest.json"
    histories, history_entries = training_section(args.training_root + args.geometry_root, assets, output)
    manifest["training_histories"] = history_entries
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")
    nav = ' · '.join(f'<a href="#{tag}">{esc(name)}</a>' for tag, name, _ in sections)
    command = f"bash scripts/shared/run_generalization_study.sh {date}"
    diagnostic_section = ''
    if any(diagnostics.values()):
        diagnostic_section = '<section id="training-diagnostics"><h2>Loss diagnostics on evaluation equations</h2><p>These component measurements describe held-out equations, not training progress. Smaller raw losses do not establish better solution accuracy across representations.</p>'
        for key, group in diagnostics.items():
            diagnostic_section += paired_figure_row(key, group['label'], group['figures'])
        diagnostic_section += '</section>'
    export_browser_assets(output)
    page = Template((UI_DIR / "study.html").read_text()).substitute(
        title_date=date,
        date=date,
        figure_count=total,
        section_links=nav,
        training_link=' · <a href="#training-history">Training histories</a>' if histories else '',
        diagnostics_link=' · <a href="#training-diagnostics">Loss diagnostics</a>' if diagnostic_section else '',
        experiment_rows=''.join(rows),
        completed_count=completed,
        earlier_note=' The figures below also include earlier saved experiments.' if any((not pair[3] for pair in pairs)) else '',
        run_command=esc(command),
        sections=''.join((section for _, _, section in sections)),
        histories=histories,
        diagnostics=diagnostic_section,
        manifest_url=manifest_path.relative_to(output).as_posix(),
    )
    target = output / f"{stem}.html"
    target.write_text(page)
    print(f"{target}\n{total} paired figures; {completed}/15 matched experiment groups")
    return target, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=dt.date.today().isoformat())
    parser.add_argument("--output", type=Path, default=ROOT / "studies/webui")
    parser.add_argument("--panel-data", action="append", type=Path, help="Saved *_power_series.json / *_eigenvalue.json directory; repeatable")
    parser.add_argument("--geometry-root", action="append", type=Path, default=[], help="Recursively discover paired geometry panelsets; repeatable")
    parser.add_argument("--training-root", action="append", type=Path, help="Discover base-model loss.csv histories; repeatable")
    args = parser.parse_args()
    args.panel_data = args.panel_data if args.panel_data is not None else []
    args.training_root = args.training_root if args.training_root is not None else []
    if not args.geometry_root:
        args.geometry_root = [ROOT / path for path in read(ROOT / "scripts/command-center/active-runs.json")["run_roots"]]
    build(args)


if __name__ == "__main__":
    main()
