"""A fixed-plane PSF and MTF comparison drawn from the sequential JSON report."""

from __future__ import annotations

from io import BytesIO


def image_png(report: dict) -> bytes:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    rows = report["imaging"]["wavelengths"]
    fig = Figure(figsize=(11, 5.3), dpi=140, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ink, muted = "#172d40", "#485f70"
    fig.text(.075, .90, report["name"], fontsize=18, color=ink, weight="bold", parse_math=False)
    fig.text(.075, .837, f"On-axis scalar diffraction    /    {report['entrance_pupil_mm']:g} mm pupil"
             f"    /    image plane {report['image_gap_mm']:.4f} mm behind the last vertex",
             fontsize=10, color=muted)
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=.075, right=.97, top=.70, bottom=.225, wspace=.245)
    colors = ("#2267ad", "#00826f", "#cc4629", "#7254aa", "#a66500", "#425364")
    extent = 0.0
    for i, row in enumerate(rows):
        style = dict(color=colors[i % len(colors)], lw=1.9, label=f"{row['wavelength_nm']:g} nm")
        left.plot(row["radius_um"], row["psf"], **style)
        right.plot(row["frequency_lp_mm"], row["mtf"], **style)
        # Zoom in on the significant rings. The JSON retains the full radial grid.
        threshold = .01 * max(row["psf"])
        outer = max(r for r, p in zip(row["radius_um"], row["psf"]) if p >= threshold)
        extent = max(extent, 1.25 * outer, 1.5 * row["wavelength_nm"] / 1000 / row["numerical_aperture"])
    left.set_title("Point spread   /   relative to ideal peak", loc="left", color=ink, pad=12, fontsize=11)
    right.set_title("Incoherent modulation transfer", loc="left", color=ink, pad=12, fontsize=11)
    left.set_xlabel("Image radius (µm)", color=muted, labelpad=7)
    right.set_xlabel("Spatial frequency (lp/mm)", color=muted, labelpad=7)
    right.set_ylim(0, 1.025)
    left.set_ylim(bottom=0)
    for ax in (left, right):
        ax.set_xlim(left=0)
        ax.set_axisbelow(True)
        ax.grid(color="#e2e9ef", lw=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=muted, labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(6))
    left.set_xlim(0, extent)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .098), ncols=min(7, len(rows)),
               frameon=False, labelcolor=ink, fontsize=9)
    out = BytesIO()
    canvas.print_figure(out, format="png", bbox_inches="tight", pad_inches=.25)
    return out.getvalue()
