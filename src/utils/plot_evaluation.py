"""Plot daily ranking metrics and trailing means using only the standard library."""

import csv
import json
from html import escape


def plot(directory):
    with (directory / "daily.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    meta = json.loads((directory / "summary.json").read_text(encoding="utf8"))
    title = f"Next-day views ? {meta['model']}"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 552" width="900" height="552">',
        '<rect width="900" height="552" fill="#f7f9fc" rx="12"/>',
        '<g font-family="Segoe UI,Arial,sans-serif" fill="#1a334c">',
    ]

    def label(x, y, text, size=13, weight=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{escape(str(text))}</text>'
        )

    label(28, 34, title, 22, 700)
    denominator = (
        meta["requests"] if meta.get("ndcg_empty_targets") == "zero" else meta["scored"]
    )
    label(
        28,
        59,
        f"{denominator:,} NDCG requests ? {meta['scored_days']} days ? "
        f"target day relative to collection",
        14,
    )
    label(590, 33, "Thin line    Daily score")
    label(590, 56, f"Thick line   {meta['window']}-day trailing mean")
    for j, (key, name, color) in enumerate(
        [
            ("ndcg_at_10", "NDCG@10", "#2459a6"),
            ("recall_at_100", "Recall@100", "#007967"),
        ]
    ):
        y0 = 119 + j * 230
        values = [float(r[key]) for r in rows if r[key]]
        label(28, y0 - 17, name, 17, 700)
        if not values:
            label(85, y0 + 70, "No eligible next-day views")
            continue
        label(655, y0 - 17, f"Daily mean   {meta['daily_mean'][key]:.5f}", 14, 600)
        pad = max(0.001, (max(values) - min(values)) * 0.1)
        low, high = max(0, min(values) - pad), min(1, max(values) + pad)
        for i in range(5):
            y = y0 + i * 37
            label(24, y + 4, f"{high - i * (high - low) / 4:.4f}")
            svg.append(f'<path d="M85 {y}H865" stroke="#d7e0ea"/>')
        for prefix, stroke, opacity in [("", 1.5, 0.48), ("rolling_", 3, 1)]:
            previous = None
            for i, row in enumerate(rows):
                x = 85 + 780 * i / max(len(rows) - 1, 1)
                if not prefix and i % max(1, (len(rows) + 13) // 14) == 0:
                    label(x - 8, y0 + 169, row["day"])
                if not row[prefix + key]:
                    previous = None
                    continue
                value = float(row[prefix + key])
                y = y0 + 148 * (high - value) / (high - low)
                if previous:
                    svg.append(
                        f'<path d="M{previous}L{x} {y}" stroke="{color}" stroke-width="{stroke}" opacity="{opacity}"/>'
                    )
                svg.append(
                    f'<circle cx="{x}" cy="{y}" r="2.6" fill="{color}" opacity="{opacity}">'
                    f"<title>Day {row['day']} ? {value:.6f}</title></circle>"
                )
                previous = f"{x} {y}"
    (directory / "trend.svg").write_text("".join(svg) + "</g></svg>", encoding="utf8")
