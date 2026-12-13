"""Build the project report (docs/index.html, served by GitHub Pages) from results/.

Every number and figure comes from files in results/: result rows written by
eval.py on Kaggle, per-clip In-the-Wild scores, and run metadata. Needs only numpy.
Metrics are recomputed from the scores and checked against the eval.py rows.

    python report/build_report.py
"""
from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "docs" / "index.html"
REPO = "https://github.com/pridelique/audio-visual-deepfake-detection"
COLAB = ("https://colab.research.google.com/github/pridelique/audio-visual-deepfake-detection"
         "/blob/main/notebooks/03_demo.ipynb")
N_BOOT = 1000


# ---------- data ----------

def read_rows() -> dict:
    rows = {}
    for f in sorted((RES / "rows").glob("*.csv")):
        with open(f, encoding="utf-8") as fh:
            r = next(csv.DictReader(fh))
        rows[f.stem] = r
    return rows


def read_scores(name: str):
    with open(RES / "scores" / f"{name}.csv", encoding="utf-8") as fh:
        rd = list(csv.DictReader(fh))
    return (np.array([int(r["label"]) for r in rd]), np.array([float(r["score"]) for r in rd]))


def meta(name: str) -> dict:
    return json.loads((RES / "meta" / f"{name}.json").read_text(encoding="utf-8"))


# ---------- metrics (numpy, label 1 = fake, higher score = more fake) ----------

def roc(y, s):
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps, fps = np.cumsum(y)[last], np.cumsum(1 - y)[last]
    return np.r_[0, fps / fps[-1]], np.r_[0, tps / tps[-1]], np.r_[np.inf, s[last]]


def auc(y, s) -> float:
    fpr, tpr, _ = roc(y, s)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def eer(y, s) -> tuple[float, float]:
    fpr, tpr, thr = roc(y, s)
    fnr = 1 - tpr
    i = int(np.flatnonzero(fnr <= fpr)[0])
    if i == 0:
        return float(fpr[0]), float(thr[0])
    d0, d1 = fnr[i - 1] - fpr[i - 1], fnr[i] - fpr[i]
    w = d0 / (d0 - d1) if d0 != d1 else 0.0
    rate = fpr[i - 1] + w * (fpr[i] - fpr[i - 1])
    t1 = thr[i] if np.isfinite(thr[i - 1]) is False else thr[i - 1] + w * (thr[i] - thr[i - 1])
    return float(rate), float(t1)


def bootstrap(y, s, n=N_BOOT, seed=0):
    """Stratified percentile bootstrap: resample within each class, keep class counts."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    e, a = [], []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        e.append(eer(y[idx], s[idx])[0])
        a.append(auc(y[idx], s[idx]))
    q = lambda v: [float(x) for x in np.quantile(v, [0.025, 0.975])]  # noqa: E731
    return q(e), q(a)


# ---------- svg helpers ----------

W, H = 640, 340
ML, MR, MT, MB = 56, 24, 20, 48


def esc(s) -> str:
    return html.escape(str(s), quote=True)


class Plot:
    def __init__(self, x0, x1, y0, y1, w=W, h=H, ml=ML, mr=MR, mt=MT, mb=MB, logx=False):
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1
        self.w, self.h, self.ml, self.mr, self.mt, self.mb, self.logx = w, h, ml, mr, mt, mb, logx
        self.parts: list[str] = []

    def X(self, v):
        if self.logx:
            v, a, b = math.log10(v), math.log10(self.x0), math.log10(self.x1)
        else:
            a, b = self.x0, self.x1
        return self.ml + (v - a) / (b - a) * (self.w - self.ml - self.mr)

    def Y(self, v):
        return self.h - self.mb - (v - self.y0) / (self.y1 - self.y0) * (self.h - self.mt - self.mb)

    def grid(self, xticks, yticks, xfmt=str, yfmt=str, xlabel="", ylabel=""):
        p = self.parts
        for v in yticks:
            y = self.Y(v)
            p.append(f'<line x1="{self.ml}" x2="{self.w - self.mr}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
            p.append(f'<text x="{self.ml - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{esc(yfmt(v))}</text>')
        for v in xticks:
            x = self.X(v)
            p.append(f'<text x="{x:.1f}" y="{self.h - self.mb + 18}" class="tick" text-anchor="middle">{esc(xfmt(v))}</text>')
        p.append(f'<line x1="{self.ml}" x2="{self.w - self.mr}" y1="{self.Y(self.y0):.1f}" y2="{self.Y(self.y0):.1f}" class="axis"/>')
        if xlabel:
            p.append(f'<text x="{(self.ml + self.w - self.mr) / 2:.1f}" y="{self.h - 8}" class="label" text-anchor="middle">{esc(xlabel)}</text>')
        if ylabel:
            cy = (self.mt + self.h - self.mb) / 2
            p.append(f'<text x="14" y="{cy:.1f}" class="label" text-anchor="middle" transform="rotate(-90 14 {cy:.1f})">{esc(ylabel)}</text>')

    def line(self, xs, ys, cls, tip):
        d = " ".join(f"{'M' if i == 0 else 'L'}{self.X(x):.1f},{self.Y(y):.1f}" for i, (x, y) in enumerate(zip(xs, ys)))
        self.parts.append(f'<path d="{d}" class="line {cls}"><title>{esc(tip)}</title></path>')

    def area(self, xs, ys, cls):
        d = " ".join(f"{'M' if i == 0 else 'L'}{self.X(x):.1f},{self.Y(y):.1f}" for i, (x, y) in enumerate(zip(xs, ys)))
        d += f" L{self.X(xs[-1]):.1f},{self.Y(self.y0):.1f} L{self.X(xs[0]):.1f},{self.Y(self.y0):.1f} Z"
        self.parts.append(f'<path d="{d}" class="area {cls}"/>')

    def dot(self, x, y, cls, tip, r=4.5):
        self.parts.append(f'<g class="hit"><circle cx="{self.X(x):.1f}" cy="{self.Y(y):.1f}" r="12" class="target"/>'
                          f'<circle cx="{self.X(x):.1f}" cy="{self.Y(y):.1f}" r="{r}" class="dot {cls}"/>'
                          f'<title>{esc(tip)}</title></g>')

    def vref(self, x, name, anchor="start"):
        px = self.X(x)
        dx = 6 if anchor == "start" else -6
        self.parts.append(f'<line x1="{px:.1f}" x2="{px:.1f}" y1="{self.mt}" y2="{self.Y(self.y0):.1f}" class="ref"><title>{esc(name)}</title></line>')
        self.parts.append(f'<text x="{px + dx:.1f}" y="{self.mt + 10}" class="refname" text-anchor="{anchor}">{esc(name)}</text>')

    def text(self, x, y, s, anchor="start", cls="annot"):
        self.parts.append(f'<text x="{self.X(x):.1f}" y="{self.Y(y):.1f}" class="{cls}" text-anchor="{anchor}">{esc(s)}</text>')

    def svg(self, label):
        return (f'<svg viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{esc(label)}">'
                + "".join(self.parts) + "</svg>")


def legend(items) -> str:
    return '<div class="legend">' + "".join(
        f'<span><i class="key {cls}"></i>{esc(name)}</span>' for cls, name in items) + "</div>"


def figure(title, sub, body, caption) -> str:
    return (f'<figure><figcaption class="ftitle">{esc(title)}</figcaption>'
            f'<p class="fsub">{sub}</p>{body}<p class="caption">{caption}</p></figure>')


# ---------- figures ----------

def fig_roc(curves) -> str:
    p = Plot(0, 1, 0, 1, h=380)
    t = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    p.grid(t, t, lambda v: f"{v:.1f}", lambda v: f"{v:.1f}", "False positive rate (real clips called fake)",
           "True positive rate (fakes caught)")
    p.parts.append(f'<line x1="{p.X(0):.1f}" y1="{p.Y(0):.1f}" x2="{p.X(1):.1f}" y2="{p.Y(1):.1f}" class="ref"/>')
    p.text(0.62, 0.55, "chance", cls="refname")
    for cls, name, (y, s), e in curves:
        fpr, tpr, _ = roc(y, s)
        k = np.unique(np.linspace(0, len(fpr) - 1, 400).astype(int))
        p.area(fpr[k], tpr[k], cls)
        p.line(fpr[k], tpr[k], cls, f"{name}: AUC {auc(y, s):.3f}")
        p.dot(e, 1 - e, cls, f"{name}: EER {e:.3f} (false positive rate = miss rate)")
        p.text(e + 0.03, 1 - e - 0.03, f"EER {e:.3f}")
    return p.svg("ROC curves on In-the-Wild")


def fig_hist(y, s, val_thr, itw_thr) -> str:
    lo, hi = -10.0, 18.0
    bins = np.linspace(lo, hi, 57)
    p = Plot(lo, hi, 0, 0.12)
    p.grid(range(-10, 19, 4), [0, 0.04, 0.08, 0.12], str, lambda v: f"{v:.0%}",
           "Score from the voice detector (higher = more likely fake)", "Share of clips")
    for cls, lab, name in [("s1", 0, "Real"), ("s2", 1, "Fake")]:
        h, _ = np.histogram(np.clip(s[y == lab], lo, hi - 1e-9), bins)
        f = h / h.sum()
        xs = np.repeat(bins, 2)[1:-1]
        ys = np.repeat(f, 2)
        p.area(xs, ys, cls)
        p.line(xs, ys, cls, f"{name} clips (n = {int((y == lab).sum()):,})")
    p.vref(val_thr, f"threshold from ASVspoof {val_thr:+.2f}", "end")
    p.vref(itw_thr, f"In-the-Wild equal-error point {itw_thr:+.2f}")
    return p.svg("Score distributions on In-the-Wild")


def fig_ci(rows) -> str:
    names = [r[0] for r in rows]
    h = 70 + 62 * len(rows)
    p = Plot(0, 0.5, 0, len(rows), h=h, ml=210, mt=12, mb=44)
    xt = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
    for v in xt:
        x = p.X(v)
        p.parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{p.mt}" y2="{p.Y(0):.1f}" class="grid"/>')
        p.parts.append(f'<text x="{x:.1f}" y="{h - p.mb + 18}" class="tick" text-anchor="middle">{v:.1f}</text>')
    p.parts.append(f'<text x="{(p.ml + p.w - p.mr) / 2:.1f}" y="{h - 8}" class="label" text-anchor="middle">'
                   'Equal error rate, lower is better</text>')
    for i, (name, kind, pts) in enumerate(rows):
        yc = len(rows) - i - 0.5
        p.parts.append(f'<text x="{p.ml - 12}" y="{p.Y(yc) - 2:.1f}" class="rowname" text-anchor="end">{esc(name)}</text>')
        p.parts.append(f'<text x="{p.ml - 12}" y="{p.Y(yc) + 14:.1f}" class="tick" text-anchor="end">{esc(kind)}</text>')
        for off, (cls, model, e, ci) in zip([0.17, -0.17], pts):
            yy = yc + off
            p.parts.append(f'<line x1="{p.X(ci[0]):.1f}" x2="{p.X(ci[1]):.1f}" y1="{p.Y(yy):.1f}" y2="{p.Y(yy):.1f}" class="whisker {cls}"/>')
            p.dot(e, yy, cls, f"{name}, {model}: EER {e:.3f}, 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
            p.parts.append(f'<text x="{p.X(ci[1]) + 8:.1f}" y="{p.Y(yy) + 4:.1f}" class="annot">{e:.3f}</text>')
    return p.svg("Equal error rate with 95% intervals")


def fig_effnet(hist) -> str:
    p = Plot(0.6, len(hist) + 0.4, 0, 0.06, w=310, h=250, ml=48, mr=16)
    p.grid(range(1, len(hist) + 1), [0, 0.02, 0.04, 0.06], str, lambda v: f"{v:.2f}", "Epoch", "Val EER")
    xs, ys = [h["epoch"] for h in hist], [h["val_eer"] for h in hist]
    p.line(xs, ys, "s2", "EfficientNet-B4 val EER per epoch")
    for x, y, h in zip(xs, ys, hist):
        p.dot(x, y, "s2", f"epoch {x}: val EER {y:.4f}, val AUC {h['val_auc']:.4f}, train loss {h['loss']:.4f}", r=4)
    return p.svg("EfficientNet-B4 validation EER per epoch")


def fig_clip(sweep) -> str:
    p = Plot(5e-4, 2, 0, 0.3, w=310, h=250, ml=48, mr=24, logx=True)
    cs = [r["C"] for r in sweep]
    p.grid(cs, [0, 0.1, 0.2, 0.3], lambda v: f"{v:g}", lambda v: f"{v:.1f}", "C (log scale)", "Val EER")
    p.line(cs, [r["val_eer"] for r in sweep], "s1", "CLIP + LR val EER per C")
    for r in sweep:
        p.dot(r["C"], r["val_eer"], "s1", f"C = {r['C']:g}: val EER {r['val_eer']:.4f}, val AUC {r['val_auc']:.4f}", r=4)
    return p.svg("CLIP head validation EER per C")


def fig_layers(metas, lr_layer) -> str:
    layers = [int(k) for k in metas[0]["layer_weights"]]
    w = np.array([[m["layer_weights"][str(l)] for l in layers] for m in metas])
    p = Plot(-1, 25, 0, 0.2, h=300)
    p.grid(layers, [0, 0.05, 0.1, 0.15, 0.2], str, lambda v: f"{v:.2f}", "XLS-R layer (0 = first, 24 = last)",
           "Learned layer weight")
    bw = 16
    for j, l in enumerate(layers):
        x, top = p.X(l), p.Y(w[:, j].mean())
        base = p.Y(0)
        r = 4 if base - top > 4 else 0
        d = (f"M{x - bw / 2:.1f},{base:.1f} L{x - bw / 2:.1f},{top + r:.1f} Q{x - bw / 2:.1f},{top:.1f} {x - bw / 2 + r:.1f},{top:.1f} "
             f"L{x + bw / 2 - r:.1f},{top:.1f} Q{x + bw / 2:.1f},{top:.1f} {x + bw / 2:.1f},{top + r:.1f} L{x + bw / 2:.1f},{base:.1f} Z")
        tip = f"layer {l}: mean weight {w[:, j].mean():.3f} (seeds {', '.join(f'{v:.3f}' for v in w[:, j])})"
        p.parts.append(f'<g class="hit"><rect x="{x - 14:.1f}" y="{p.mt}" width="28" height="{base - p.mt:.1f}" class="target"/>'
                       f'<path d="{d}" class="bar s1"/><title>{esc(tip)}</title></g>')
        p.parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{p.Y(w[:, j].min()):.1f}" y2="{p.Y(w[:, j].max()):.1f}" class="whisker ink"/>')
    p.vref(lr_layer + 0.6, f"layer {lr_layer}: picked on validation data")
    return p.svg("Learned XLS-R layer weights")


# ---------- page ----------

def confusion(title, counts, note) -> str:
    """counts = (tn, fp, fn, tp). Rows: the true label; columns: what the detector said.
    Cell shade follows the share of the row, so each row reads on its own."""
    tn, fp, fn, tp = counts
    def c(n, row_total, correct):
        share = n / row_total if row_total else 0
        return (f'<td class="cm {"ok" if correct else "bad"}" style="--a:{0.12 + 0.7 * share:.2f}">'
                f'<b>{n:,}</b><span>{share:.0%} of row</span></td>')
    real, fake = tn + fp, fn + tp
    acc = (tn + tp) / (real + fake)
    return (f'<div class="cmwrap"><div class="ftitle">{esc(title)}</div><table class="cmt">'
            '<tr><th></th><th>Said real</th><th>Said fake</th></tr>'
            f'<tr><th>Real clips</th>{c(tn, real, True)}{c(fp, real, False)}</tr>'
            f'<tr><th>Fake clips</th>{c(fn, fake, False)}{c(tp, fake, True)}</tr>'
            f'</table><p class="caption">Accuracy {acc:.2f}. {note}</p></div>')


def counts_at(y, s, thr):
    pred = s > thr
    return (int(((y == 0) & ~pred).sum()), int(((y == 0) & pred).sum()),
            int(((y == 1) & ~pred).sum()), int(((y == 1) & pred).sum()))


def counts_from_eer(e, n, n_fake):
    """At the equal-error point both error rates equal the EER, so the matrix follows from EER and class sizes."""
    n_real = n - n_fake
    fp, fn = round(e * n_real), round(e * n_fake)
    return (n_real - fp, fp, fn, n_fake - fn)


def fmt_ci(ci) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def build():
    rows = read_rows()
    itw = {m: read_scores(f"{m}__itw") for m in ["aasist_pretrained", "xlsr_lr", "xlsr_mlp_s0", "xlsr_mlp_s1", "xlsr_mlp_s2"]}
    stats = {}
    for m, (y, s) in itw.items():
        e, t = eer(y, s)
        a = auc(y, s)
        r = rows[f"{m}__itw"]
        assert abs(e - float(r["eer"])) < 1e-3 and abs(a - float(r["auc"])) < 1e-3, (m, e, a, r)
        eci, aci = bootstrap(y, s) if m in ("aasist_pretrained", "xlsr_lr") else ([np.nan] * 2, [np.nan] * 2)
        stats[m] = dict(eer=e, auc=a, thr=t, eer_ci=eci, auc_ci=aci, acc=float(r["acc"]))
        print(f"{m:18s} EER {e:.4f} {fmt_ci(eci)}  AUC {a:.4f} {fmt_ci(aci)}")
    vs = meta("video_summary")
    vci = vs["bootstrap_95ci"]
    lr_meta, eff = meta("xlsr_lr"), meta("effnet_b4_s0")
    y, s = itw["xlsr_lr"]
    real_flagged = float((s[y == 0] > lr_meta["val_eer_threshold"]).mean())
    mlp = [stats[f"xlsr_mlp_s{i}"] for i in range(3)]
    mlp_e = np.array([m["eer"] for m in mlp])
    mlp_a = np.array([m["auc"] for m in mlp])
    v = lambda m, t, k: float(rows[f"{m}__{t}"][k])  # noqa: E731
    a_base, a_ours = stats["aasist_pretrained"], stats["xlsr_lr"]

    roc_svg = fig_roc([("s1", "XLS-R + small classifier (ours)", itw["xlsr_lr"], a_ours["eer"]),
                       ("s2", "AASIST (baseline)", itw["aasist_pretrained"], a_base["eer"])])
    hist_svg = fig_hist(y, s, lr_meta["val_eer_threshold"], a_ours["thr"])
    ci_svg = fig_ci([
        ("In-the-Wild", "voice, new dataset", [
            ("s1", "XLS-R + classifier", a_ours["eer"], a_ours["eer_ci"]),
            ("s2", "AASIST", a_base["eer"], a_base["eer_ci"])]),
        ("DFDC sample", "face, new dataset", [
            ("s1", "CLIP + classifier", v("clip_lr", "dfdc_sample", "eer"), vci["clip_lr__dfdc_sample"]["eer_ci"]),
            ("s2", "EfficientNet-B4", v("effnet_b4_s0", "dfdc_sample", "eer"), vci["effnet_b4_s0__dfdc_sample"]["eer_ci"])]),
        ("Celeb-DF v2 test", "face, same dataset", [
            ("s1", "CLIP + classifier", v("clip_lr", "celebdf_v2_test", "eer"), vci["clip_lr__celebdf_v2_test"]["eer_ci"]),
            ("s2", "EfficientNet-B4", v("effnet_b4_s0", "celebdf_v2_test", "eer"), vci["effnet_b4_s0__celebdf_v2_test"]["eer_ci"])]),
    ])
    eff_svg, clip_svg = fig_effnet(eff["history"]), fig_clip(vs["clip_lr_C_sweep_on_celebdf_val"])
    layers_svg = fig_layers([meta(f"xlsr_mlp_s{i}") for i in range(3)], lr_meta["layer"])

    yb, sb = itw["aasist_pretrained"]
    vrow = lambda m, t: rows[f"{m}__{t}"]  # noqa: E731
    def eer_cm(m, t):
        r = vrow(m, t)
        return counts_from_eer(float(r["eer"]), int(r["n"]), int(r["n_fake"]))
    cms_known = ('<div class="cmgrid">'
                 + confusion("Voice, AASIST, ASVspoof 2019 test", eer_cm("aasist_pretrained", "asvspoof19_la_eval"),
                             "71,237 clips. Same kind of data as training.")
                 + confusion("Face, EfficientNet-B4, Celeb-DF v2 test", eer_cm("effnet_b4_s0", "celebdf_v2_test"),
                             "518 videos. Same kind of data as training.")
                 + "</div>")
    cms_new = ('<div class="cmgrid">'
               + confusion("Voice, AASIST baseline, In-the-Wild", counts_at(yb, sb, a_base["thr"]),
                           "31,779 clips the model has never seen.")
               + confusion("Voice, XLS-R + classifier (ours), In-the-Wild", counts_at(y, s, a_ours["thr"]),
                           "Same clips. {:,} more real clips and {:,} more fakes called correctly than the baseline.".format(
                               counts_at(y, s, a_ours["thr"])[0] - counts_at(yb, sb, a_base["thr"])[0],
                               counts_at(y, s, a_ours["thr"])[3] - counts_at(yb, sb, a_base["thr"])[3]))
               + "</div>")

    def tr(cells, head=False):
        tag = "th" if head else "td"
        return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"

    def cell(m, t, k, bold=False):
        val = f"{v(m, t, k):.3f}"
        return (f"<b>{val}</b>" if bold else val) + " " + fmt_ci(vci[f"{m}__{t}"][f"{k}_ci"])

    itw_n = "31,779 (11,816)"
    main_table = "<table>" + tr(["Test set", "Model", "Role", "EER, lower is better", "AUC, higher is better", "Clips (fake)"], True) + "".join([
        tr(["In-the-Wild", "AASIST, pre-trained", "baseline", f"{a_base['eer']:.3f} {fmt_ci(a_base['eer_ci'])}", f"{a_base['auc']:.3f} {fmt_ci(a_base['auc_ci'])}", itw_n]),
        tr(["In-the-Wild", "<b>XLS-R + logistic regression</b>", "ours", f"<b>{a_ours['eer']:.3f}</b> {fmt_ci(a_ours['eer_ci'])}", f"<b>{a_ours['auc']:.3f}</b> {fmt_ci(a_ours['auc_ci'])}", itw_n]),
        tr(["In-the-Wild", "XLS-R + small neural network, 3 runs", "variant", f"{mlp_e.mean():.3f} &plusmn; {mlp_e.std(ddof=1):.3f}", f"{mlp_a.mean():.3f} &plusmn; {mlp_a.std(ddof=1):.3f}", itw_n]),
        tr(["Celeb-DF v2 test", "EfficientNet-B4, fine-tuned", "baseline", cell("effnet_b4_s0", "celebdf_v2_test", "eer", True), cell("effnet_b4_s0", "celebdf_v2_test", "auc", True), "518 (340)"]),
        tr(["Celeb-DF v2 test", "CLIP + logistic regression", "ours", cell("clip_lr", "celebdf_v2_test", "eer"), cell("clip_lr", "celebdf_v2_test", "auc"), "518 (340)"]),
        tr(["DFDC sample", "EfficientNet-B4, fine-tuned", "baseline", cell("effnet_b4_s0", "dfdc_sample", "eer"), cell("effnet_b4_s0", "dfdc_sample", "auc"), "400 (323)"]),
        tr(["DFDC sample", "CLIP + logistic regression", "ours", cell("clip_lr", "dfdc_sample", "eer"), cell("clip_lr", "dfdc_sample", "auc"), "400 (323)"]),
    ]) + "</table>"

    page = TEMPLATE.format(
        css=CSS, repo=REPO, colab=COLAB,
        base_eer=f"{a_base['eer']:.3f}", ours_eer=f"{a_ours['eer']:.3f}",
        base_auc=f"{a_base['auc']:.3f}", ours_auc=f"{a_ours['auc']:.3f}",
        rel=f"{(1 - a_ours['eer'] / a_base['eer']):.0%}",
        aasist_la=f"{float(rows['aasist_pretrained__asvspoof19_la_eval']['eer']):.4f}",
        main_table=main_table, cms_known=cms_known, cms_new=cms_new,
        roc=figure("Voice: how well each detector separates fake from real on In-the-Wild",
                   "Both detectors learned only from ASVspoof 2019. In-the-Wild was never used before this test.",
                   legend([("s1", "XLS-R + small classifier (ours)"), ("s2", "AASIST (baseline)")]) + roc_svg,
                   f"31,779 clips. A curve closer to the top-left corner is better. The dots mark the equal error rate. "
                   f"AUC {a_ours['auc']:.3f} for ours against {a_base['auc']:.3f} for AASIST. Hover over a curve or dot to see values."),
        ci=figure("Equal error rate on each test set",
                  "Dots are the measured error; bars are 95% confidence intervals. Voice intervals come from 1,000 "
                  "bootstrap resamples of the per-clip scores; face intervals were computed the same way in notebook 02.",
                  legend([("s1", "Frozen pre-trained model + small classifier (ours)"), ("s2", "Baseline")]) + ci_svg,
                  "Voice: the bars do not overlap, so the gain is real. Face: EfficientNet-B4 clearly wins on Celeb-DF; "
                  "on DFDC the bars overlap, so 400 videos cannot tell the two models apart."),
        hist=figure("Why one fixed threshold fails on new data",
                    "How the voice detector scores real and fake clips from In-the-Wild.",
                    legend([("s1", "Real clips"), ("s2", "Fake clips")]) + hist_svg,
                    f"Fake clips still score higher than real ones (AUC {a_ours['auc']:.3f}), but both groups move to "
                    f"the right of the threshold chosen on ASVspoof. At that threshold {real_flagged:.1%} of real "
                    f"clips are called fake, and accuracy drops to {a_ours['acc']:.2f}. The ranking carries over to "
                    "new data; the threshold does not."),
        layers=figure("Which XLS-R layers are most useful",
                      "Weight that the small neural network gives each layer, averaged over 3 training runs "
                      "(the thin line shows the range across runs).",
                      layers_svg,
                      "Both classifiers prefer the lower-middle layers, around layer 6. The last layers are tuned to "
                      "XLS-R's own pre-training task and help less."),
        selection=('<div class="pair">'
                   + figure("EfficientNet-B4: choosing the epoch", "Validation error on Celeb-DF after each training epoch.", eff_svg,
                            f"Epoch {eff['best_epoch']} gave the lowest validation error ({eff['val_eer']:.4f}). Training "
                            "stopped after 2 more epochs without improvement.")
                   + figure("CLIP classifier: choosing C", "Validation error on Celeb-DF for each value of C "
                            "(smaller C = simpler model).", clip_svg,
                            "C = 0.001, the smallest value tried, gave the lowest error. Even smaller values might help, "
                            "but they were not tried after the test results were known, to keep the test fair.")
                   + "</div>"),
        mlp_e=f"{mlp_e.mean():.3f}", mlp_sd=f"{mlp_e.std(ddof=1):.3f}",
        real_flagged=f"{real_flagged:.1%}",
        lr_layer=lr_meta["layer"], lr_val=f"{lr_meta['val_eer']:.4f}",
        demo_thr=f"{a_ours['thr']:.2f}",
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8", newline="\n")
    print("wrote", OUT.relative_to(ROOT))


CSS = """
:root{color-scheme:light;--surface:#ffffff;--surface-2:#f6f6f4;--text:#191919;--text-2:#666666;--grid:#e6e6e6;--axis:#bdbdbd;
--s1:#257de0;--s2:#f47230;--link:#1b64be;--rule:#e2e2e2}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--surface:#191919;--surface-2:#222222;--text:#efefef;--text-2:#9c9c9c;
--grid:#2e2e2e;--axis:#4a4a4a;--s1:#338ced;--s2:#e76624;--link:#6aabf1;--rule:#333333}}
*{box-sizing:border-box}
body{margin:0;background:var(--surface);color:var(--text);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
main{max-width:860px;margin:0 auto;padding:48px 24px 96px}
h1{font-size:2rem;line-height:1.2;margin:0 0 8px;letter-spacing:-.01em}
h2{font-size:1.35rem;margin:56px 0 12px;padding-top:16px;border-top:1px solid var(--rule)}
h3{font-size:1.05rem;margin:28px 0 8px}
p,li{color:var(--text)} .lede{font-size:1.1rem;color:var(--text-2);margin:0 0 24px}
a{color:var(--link)} code{font:13px/1.4 ui-monospace,SFMono-Regular,Consolas,monospace;background:var(--surface-2);padding:1px 5px;border-radius:4px}
.links{display:flex;flex-wrap:wrap;gap:10px;margin:0 0 32px}
.links a{border:1px solid var(--rule);border-radius:6px;padding:6px 12px;text-decoration:none;font-size:.95rem}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:24px 0}
.tile{background:var(--surface-2);border-radius:8px;padding:14px 16px}
.tile .k{font-size:.85rem;color:var(--text-2)} .tile .v{font-size:1.6rem;font-weight:600;line-height:1.3}
.tile .d{font-size:.85rem;color:var(--text-2)}
table{width:100%;border-collapse:collapse;font-size:.9rem;margin:16px 0}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--rule);vertical-align:top}
th{font-weight:600;color:var(--text-2);font-size:.8rem}
td:nth-child(n+4){font-variant-numeric:tabular-nums}
figure{margin:32px 0} .ftitle{font-weight:600} .fsub{margin:2px 0 8px;color:var(--text-2);font-size:.9rem}
.caption{color:var(--text-2);font-size:.9rem;margin-top:6px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:24px} .pair figure{margin:16px 0}
@media (max-width:700px){.pair{grid-template-columns:1fr}}
svg{width:100%;height:auto;display:block;overflow:visible}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:.85rem;color:var(--text);margin:4px 0 6px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.key{display:inline-block;width:14px;height:4px;border-radius:2px} .key.s1{background:var(--s1)} .key.s2{background:var(--s2)}
.grid{stroke:var(--grid);stroke-width:1} .axis{stroke:var(--axis);stroke-width:1}
.tick{fill:var(--text-2);font-size:11px} .label{fill:var(--text-2);font-size:12px}
.rowname{fill:var(--text);font-size:13px;font-weight:600} .annot{fill:var(--text);font-size:11px}
.refname{fill:var(--text-2);font-size:11px}
.demo video{width:100%;border-radius:8px;border:1px solid var(--rule);display:block}
.cmgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:20px;margin:16px 0 8px}
.cmwrap .ftitle{font-size:.9rem;min-height:2.6em}
.cmt{margin:6px 0;table-layout:fixed} .cmt th,.cmt td{text-align:center;border:none;padding:4px}
.cmt th{font-size:.75rem} .cmt tr th:first-child{text-align:right;width:28%}
td.cm{border-radius:6px;padding:10px 4px;border:2px solid var(--surface)}
td.cm b{display:block;font-size:1.05rem} td.cm span{font-size:.72rem;color:var(--text-2)}
td.cm.ok{background:rgb(24 128 56 / var(--a))} td.cm.bad{background:rgb(217 48 37 / var(--a))}
.ref{stroke:var(--text-2);stroke-width:1.5;stroke-dasharray:6 4;fill:none}
.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.line.s1{stroke:var(--s1)} .line.s2{stroke:var(--s2)}
.area.s1{fill:var(--s1);opacity:.1} .area.s2{fill:var(--s2);opacity:.1}
.dot{stroke:var(--surface);stroke-width:2} .dot.s1{fill:var(--s1)} .dot.s2{fill:var(--s2)}
.bar.s1{fill:var(--s1)} .whisker{stroke-width:2;stroke-linecap:round} .whisker.s1{stroke:var(--s1)} .whisker.s2{stroke:var(--s2)}
.whisker.ink{stroke:var(--text-2);stroke-width:1.5}
.target{fill:transparent} .hit:hover .dot{r:6} .hit:hover .bar{opacity:.85}
.note{background:var(--surface-2);border-radius:8px;padding:12px 16px;font-size:.95rem}
footer{margin-top:64px;color:var(--text-2);font-size:.85rem}
"""

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Audio-visual deepfake detection on unseen data</title>
<meta name="description" content="Can a frozen pre-trained model with a small classifier detect deepfakes from a dataset it has never seen?">
<style>{css}</style>
</head>
<body>
<main>
<h1>Audio-visual deepfake detection on unseen data</h1>
<p class="lede">Deepfake detectors often work well on the dataset they were trained on and fail on new data.
This project asks whether a large pre-trained model, kept frozen, with only a small classifier on top, does
better on a dataset it has never seen. It tests the idea on the voice and on the face.</p>
<div class="links">
<a href="{repo}">Code on GitHub</a>
<a href="{colab}">Try the demo (Colab)</a>
<a href="{repo}/tree/main/notebooks">Notebooks with outputs</a>
<a href="{repo}/tree/main/results">Raw results and scores</a>
</div>

<figure class="demo"><video src="media/demo.mp4" autoplay muted loop playsinline controls
poster="" aria-label="Screen recording of the demo app"></video>
<p class="caption">The demo app on two clips. Real: NASA astronaut Scott Kelly (NASA, public domain). Fake: a
Google Veo 3 video (public domain, via Wikimedia Commons) with its voice replaced by Windows text-to-speech. Only the
voice detector catches the fake: the face detector was trained on face swaps, not on fully generated video.</p></figure>

<div class="tiles">
<div class="tile"><div class="k">Voice, error on In-the-Wild</div><div class="v">{ours_eer}</div><div class="d">baseline AASIST {base_eer}: {rel} fewer errors</div></div>
<div class="tile"><div class="k">Voice, AUC on In-the-Wild</div><div class="v">{ours_auc}</div><div class="d">baseline AASIST {base_auc}</div></div>
<div class="tile"><div class="k">Face, error on DFDC (ours)</div><div class="v">0.387</div><div class="d">baseline EfficientNet-B4 0.351: no gain</div></div>
<div class="tile"><div class="k">AASIST re-tested on its own test set</div><div class="v">{aasist_la}</div><div class="d">published result 0.0083</div></div>
</div>

<h2>Summary</h2>
<ul>
<li><b>Voice: our detector wins.</b> A simple classifier on one layer of the frozen XLS-R model, trained only
on ASVspoof 2019, reaches an equal error rate of {ours_eer} on In-the-Wild. The baseline, AASIST, reaches {base_eer}.
The confidence intervals do not overlap.</li>
<li><b>Face: our detector does not win.</b> The same idea with the frozen CLIP model loses to a fine-tuned
EfficientNet-B4 on Celeb-DF, and is not clearly different from it on DFDC.</li>
<li><b>Thresholds do not carry over to new data.</b> The detectors still rank fakes above real clips on new
data, but the threshold chosen on the training data no longer fits: the voice threshold from ASVspoof calls
{real_flagged} of real In-the-Wild clips fake.</li>
<li>Every setting was chosen on validation data, with the rule written down before the run. Every test number
comes from one script, <code>eval.py</code>, on fixed data splits.</li>
</ul>

<h2>Results</h2>
<p><b>EER</b> (equal error rate) is the error rate when the detector misses as many fakes as it wrongly flags
real clips. Lower is better. <b>AUC</b> measures how well the detector ranks fakes above real clips, from 0.5
(guessing) to 1.0 (perfect). Higher is better. Both are measured per clip for the voice, and per video for the
face (the average score of 16 face crops). The numbers in brackets are 95% confidence intervals.</p>
{main_table}
{roc}
{ci}
<h3>Confusion matrices</h3>
<p>Each matrix counts how many real and fake clips the detector called correctly (green) and wrongly (red).
On data like their training data, both kinds of detector are very accurate:</p>
{cms_known}
<p>On a dataset they have never seen, every detector makes more mistakes. This is the normal picture for this
kind of test: in the paper that introduced In-the-Wild, many well-known detectors had error rates above 30%.
The question is which approach holds up better, and here the frozen XLS-R model clearly does:</p>
{cms_new}
<p class="caption">Each matrix uses the threshold where the detector misses as many fakes as it wrongly flags
real clips. For the voice on In-the-Wild this threshold is set on the test data, so it shows the balanced case;
the score chart further down explains why a threshold needs some data from the new source. The ASVspoof and
Celeb-DF matrices are worked out from the equal error rate.</p>

<h2>What the results show</h2>
<h3>Voice: a frozen pre-trained model works well on new data</h3>
<p>AASIST gets exactly its published score on its own test set (EER {aasist_la}), which shows that the test
setup is correct. On In-the-Wild, however, it is close to guessing. XLS-R was pre-trained on 436,000 hours of
speech in 128 languages without labels, and its features hold up much better: a simple classifier on top of them
cuts the error by {rel}. A small neural network that combines all layers gives EER {mlp_e} &plusmn; {mlp_sd} over
3 runs, which is the same within run-to-run variation. The simpler classifier was chosen on validation data
before testing (validation EER {lr_val}).</p>
{layers}
<h3>Face: a fine-tuned network wins on known data, and neither works well on new data</h3>
<p>EfficientNet-B4, trained end to end, is far stronger on Celeb-DF. On DFDC both models drop to an AUC of about
0.66 to 0.69. With only 400 DFDC videos the confidence intervals overlap, so the fair conclusion is that the two
are not clearly different. The frozen-CLIP idea, which works well for detecting AI-generated images, did not work
as well here for face-swap videos.</p>
{hist}
{selection}

<h2>Data and test setup</h2>
<table>
<tr><th>Dataset</th><th>Used for</th><th>Details</th></tr>
<tr><td>ASVspoof 2019 LA</td><td>voice: training, validation, check of the baseline</td><td>Training set for training. Validation set: real clips plus fake clips made by attack types that are not in the training data (A07 to A15, A17, A18). A16 and A19 copy training attacks and are left out.</td></tr>
<tr><td>In-the-Wild</td><td>voice: test on new data</td><td>All 31,779 clips: real speech and deepfakes of public figures</td></tr>
<tr><td>Celeb-DF v2</td><td>face: training, validation, test on known data</td><td>Official list of 518 test videos. Training and validation are split by person, so no one appears in both.</td></tr>
<tr><td>DFDC</td><td>face: test on new data</td><td>The 400 labelled sample videos</td></tr>
</table>
<ul>
<li><b>Fixed data splits.</b> Each split file has a fingerprint (a SHA-256 hash), and every notebook checks it before training.</li>
<li><b>Choices made on validation data only.</b> Which layer, how much regularisation, which epoch and which threshold are all picked by the lowest validation error. The rule is written in the notebook before it runs. The test sets never choose anything.</li>
<li><b>One script scores everything.</b> <code>eval.py</code> checks that each model scored exactly the clips in the split, then saves one result file per model and test set.</li>
<li><b>Confidence intervals</b> come from bootstrapping: the test set is resampled 1,000 times, keeping the number of real and fake clips the same each time.</li>
<li><b>Same input for both models.</b> Voice: the first 4 seconds at 16 kHz, as in AASIST's own tests. Face: face crops found by an OpenCV face detector, 8 frames per training video and 16 per test video.</li>
</ul>

<h2>Models</h2>
<table>
<tr><th></th><th>Ours</th><th>Baseline</th></tr>
<tr><td>Voice</td><td>XLS-R 300M, frozen. For each layer, the mean and spread of its outputs over time. A logistic regression on the best layer (layer {lr_layer}, picked on validation data).</td><td>AASIST, using the authors' pre-trained model</td></tr>
<tr><td>Face</td><td>CLIP ViT-L/14, frozen. One image embedding per face crop, then a logistic regression. Its setting C was picked from 0.001 to 1 on validation data.</td><td>EfficientNet-B4, starting from ImageNet weights and fine-tuned on 256-pixel face crops</td></tr>
</table>

<h2>Demo</h2>
<p>The demo app scores an uploaded video with two detectors: EfficientNet-B4 for the face and the XLS-R
detector for the voice. It calls the video fake if either detector does. <a href="{colab}">Run it on Colab</a>.
Because the training threshold does not fit new data, the demo uses the In-the-Wild equal-error point
({demo_thr}) as its voice threshold. It also skips any background noise before the speaker starts talking, because
the voice detector only hears the first 4 seconds and the test clips start with speech. Both choices only affect
the demo; the results above do not depend on them.</p>
<p>The recording at the top of this page shows two clips. A fully AI-generated video (Google Veo 3) with its own
AI voice was also tried: both detectors called it real. They were trained on 2019-era face swaps and voice
cloning, and newer generators leave different traces. The fake clip in the recording therefore uses an older
style of voice (Windows text-to-speech), which the voice detector catches easily.</p>

<h2>Limitations</h2>
<ul>
<li>This is a research project, not a forensic tool. The detectors make many mistakes on data unlike their training data, and their scores are not probabilities.</li>
<li>At the threshold chosen on training data, accuracy on new data is poor (voice: 0.42 to 0.49), as the score chart shows. This is why EER and AUC are the main results.</li>
<li>The voice validation set is almost too easy (every classifier makes fewer than 0.6% errors on it), so it can only weakly tell classifiers apart.</li>
<li>The face results come from one training run, and the test sets are small (78 fake videos in Celeb-DF validation; 400 videos in the DFDC sample). In 41 DFDC videos no face was found; they get the threshold as their score.</li>
<li>The first rule for choosing the voice classifier used the ASVspoof development set. That set uses the same attacks as training, so every classifier scored zero errors and the rule could not choose. It was replaced by the set of unseen attacks before the final run; notebook 01 records the change.</li>
<li>Both detectors call a fully AI-generated video from Google Veo 3, with its own AI voice, real. Newer generators are outside what the training data covers.</li>
<li>FaceForensics++ and FakeAVCeleb, planned for face training and the lip-sync check, did not arrive in time.</li>
</ul>

<h2>Future work</h2>
<ul>
<li><b>Lip-sync check.</b> Detect videos where the face and the voice each look real but do not match, using SyncNet and a small classifier trained on FakeAVCeleb.</li>
<li><b>Combined decision.</b> Learn how to weigh the face, voice and lip-sync scores together, and measure how much each one adds.</li>
<li><b>Thresholds for new data.</b> Adjust the threshold using a small sample of unlabelled clips from the new source.</li>
</ul>

<h2>How to reproduce</h2>
<p>Each experiment is one Kaggle notebook. It downloads the code, rebuilds and checks the data splits, trains the
models, tests them and prints every number on this page: <code>notebooks/01_audio_detection.ipynb</code> and
<code>notebooks/02_video_detection.ipynb</code>. This page is built from <code>results/</code> with
<code>python report/build_report.py</code>.</p>

<h2>References</h2>
<ul>
<li>Todisco et al. ASVspoof 2019: Future horizons in spoofed and fake audio detection. Interspeech 2019.</li>
<li>M&uuml;ller et al. Does audio deepfake detection generalize? Interspeech 2022 (In-the-Wild).</li>
<li>Jung et al. AASIST: Audio anti-spoofing using integrated spectro-temporal graph attention networks. ICASSP 2022.</li>
<li>Babu et al. XLS-R: Self-supervised cross-lingual speech representation learning at scale. Interspeech 2022.</li>
<li>Li et al. Celeb-DF: A large-scale challenging dataset for DeepFake forensics. CVPR 2020.</li>
<li>Dolhansky et al. The DeepFake Detection Challenge (DFDC) dataset. arXiv 2006.07397, 2020.</li>
<li>Radford et al. Learning transferable visual models from natural language supervision. ICML 2021 (CLIP).</li>
<li>Ojha et al. Towards universal fake image detectors that generalize across generative models. CVPR 2023.</li>
<li>Tan and Le. EfficientNet: Rethinking model scaling for convolutional neural networks. ICML 2019.</li>
</ul>
<footer>Research project. All datasets are used under their non-commercial research licences. No video, audio or frames from any dataset are published here.</footer>
</main>
</body>
</html>
"""


if __name__ == "__main__":
    build()
