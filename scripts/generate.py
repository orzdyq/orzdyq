#!/usr/bin/env python3
"""
Generate a Neofetch-style GitHub profile README consisting of three pure-SVG blocks:
  1. Neofetch terminal card (saturation-keyed dot-matrix portrait + live GitHub stats)
  2. Three clickable terminal-style link buttons (individual SVGs for GitHub Camo compatibility)
  3. Live 52-week contribution heatmap SVG

All data is fetched live from GitHub APIs and the contributions page on every run.
Every SVG URL in README.md carries `?v=<content-hash>` to bust GitHub's Camo proxy cache.
"""

from __future__ import annotations

import colorsys
import datetime as dt
import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, deque
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "profile.config.json"
DIST_DIR = ROOT / "dist"
README_PATH = ROOT / "README.md"

FONT_STACK = "'JetBrains Mono', 'Fira Code', 'Cascadia Code', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"


# ---------------------------------------------------------------------------
# HTTP & GitHub Data Fetching (Live)
# ---------------------------------------------------------------------------

def http_get(url: str, accept: str | None = None) -> str:
    headers = {
        "User-Agent": "neofetch-profile-generator/1.0",
    }
    if accept:
        headers["Accept"] = accept
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token and "api.github.com" in url:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_github_json(url: str) -> Any:
    raw = http_get(url, accept="application/vnd.github+json")
    return json.loads(raw)


def fetch_user(username: str) -> dict[str, Any]:
    return fetch_github_json(f"https://api.github.com/users/{urllib.parse.quote(username)}")


def fetch_repos(username: str) -> list[dict[str, Any]]:
    repos: list[dict[str, Any]] = []
    page = 1
    while True:
        url = (
            f"https://api.github.com/users/{urllib.parse.quote(username)}/repos"
            f"?per_page=100&type=owner&sort=updated&page={page}"
        )
        batch = fetch_github_json(url)
        if not isinstance(batch, list) or not batch:
            break
        repos.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return repos


def fetch_commit_count(username: str) -> int:
    q = urllib.parse.quote(f"author:{username}")
    url = f"https://api.github.com/search/commits?q={q}&per_page=1"
    data = fetch_github_json(url)
    return int(data.get("total_count", 0))


def fetch_contributions(username: str) -> tuple[int, list[dict[str, Any]]]:
    url = f"https://github.com/users/{urllib.parse.quote(username)}/contributions"
    html = http_get(url)

    total = 0
    m_total = re.search(r"([\d,]+)\s+contributions?\s+in\s+the\s+last\s+year", html, re.IGNORECASE)
    if m_total:
        total = int(m_total.group(1).replace(",", ""))

    days: list[dict[str, Any]] = []
    for tag in re.findall(r"<td\b[^>]*>", html):
        m_date = re.search(r'data-date="(\d{4}-\d{2}-\d{2})"', tag)
        m_level = re.search(r'data-level="(\d+)"', tag)
        if m_date and m_level:
            days.append(
                {
                    "date": m_date.group(1),
                    "level": max(0, min(4, int(m_level.group(1)))),
                }
            )

    # Deduplicate by date and sort chronologically
    by_date = {d["date"]: d for d in days}
    sorted_days = [by_date[k] for k in sorted(by_date.keys())]
    return total, sorted_days


def extract_top_languages(repos: list[dict[str, Any]], fallback: list[str], limit: int = 4) -> list[str]:
    lang_bytes: Counter[str] = Counter()
    # Use repo primary language; if <= 20 non-fork repos, also try /languages for finer weighting
    non_forks = [r for r in repos if not r.get("fork")]
    if non_forks and len(non_forks) <= 20:
        for repo in non_forks:
            lang_url = repo.get("languages_url")
            if lang_url:
                try:
                    langs = fetch_github_json(lang_url)
                    if isinstance(langs, dict):
                        for k, v in langs.items():
                            lang_bytes[k] += int(v)
                        continue
                except Exception:
                    pass
            if repo.get("language"):
                lang_bytes[repo["language"]] += 1
    else:
        for repo in non_forks:
            if repo.get("language"):
                lang_bytes[repo["language"]] += 1

    if lang_bytes:
        return [lang for lang, _ in lang_bytes.most_common(limit)]
    return fallback[:limit]


def format_uptime(start_iso: str, now_utc: dt.datetime) -> str:
    start = dt.datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
    if start.tzinfo is None:
        start = start.replace(tzinfo=dt.timezone.utc)

    years = now_utc.year - start.year
    months = now_utc.month - start.month
    days = now_utc.day - start.day

    if days < 0:
        prev_month_end = (now_utc.replace(day=1) - dt.timedelta(days=1)).day
        days += prev_month_end
        months -= 1
    if months < 0:
        months += 12
        years -= 1

    parts: list[str] = []
    if years > 0:
        parts.append(f"{years}y")
    if months > 0 or years > 0:
        parts.append(f"{months}m")
    parts.append(f"{days}d")
    return f"{' '.join(parts)} (since {start.strftime('%Y-%m-%d')})"


# ---------------------------------------------------------------------------
# Saturation-Based White-Background Removal & Dot-Matrix Portrait
# ---------------------------------------------------------------------------

def build_dot_matrix_svg_elements(
    image_path: Path,
    origin_x: float,
    origin_y: float,
    box_size: float,
    grid_cols: int,
    grid_rows: int,
    bg_sat_max: float = 0.18,
    bg_val_min: float = 0.78,
    flood_fill_from_border: bool = True,
    min_cell_coverage: float = 0.35,
) -> list[str]:
    """
    Convert an image into a crisp dot-matrix SVG group.

    Uses HSV saturation (combined with high value) rather than raw luminance alone
    to classify background pixels, preventing white backgrounds and soft drop shadows
    from smearing into a cloud of white dots. Flood-filling from the image borders
    preserves interior white details (e.g., collars/highlights) while cleanly cutting
    out the exterior background and its shadow halo.
    """
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))

    # Work at a clean intermediate resolution so shadow edges are segmented accurately
    work_size = max(grid_cols, grid_rows) * 4
    work_img = img.resize((work_size, work_size), Image.Resampling.LANCZOS)
    pixels = work_img.load()

    def is_bg_candidate(r: int, g: int, b: int) -> bool:
        _, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        return s <= bg_sat_max and v >= bg_val_min

    bg_mask = [[False] * work_size for _ in range(work_size)]

    if flood_fill_from_border:
        q: deque[tuple[int, int]] = deque()
        for x in range(work_size):
            for y in (0, work_size - 1):
                if not bg_mask[y][x] and is_bg_candidate(*pixels[x, y]):
                    bg_mask[y][x] = True
                    q.append((x, y))
        for y in range(work_size):
            for x in (0, work_size - 1):
                if not bg_mask[y][x] and is_bg_candidate(*pixels[x, y]):
                    bg_mask[y][x] = True
                    q.append((x, y))

        while q:
            cx, cy = q.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < work_size and 0 <= ny < work_size and not bg_mask[ny][nx]:
                    if is_bg_candidate(*pixels[nx, ny]):
                        bg_mask[ny][nx] = True
                        q.append((nx, ny))
    else:
        for y in range(work_size):
            for x in range(work_size):
                if is_bg_candidate(*pixels[x, y]):
                    bg_mask[y][x] = True

    cell_w = box_size / grid_cols
    cell_h = box_size / grid_rows
    radius = min(cell_w, cell_h) * 0.42

    step_x = work_size / grid_cols
    step_y = work_size / grid_rows

    elements: list[str] = []
    for row in range(grid_rows):
        y0 = int(row * step_y)
        y1 = max(y0 + 1, int((row + 1) * step_y))
        for col in range(grid_cols):
            x0 = int(col * step_x)
            x1 = max(x0 + 1, int((col + 1) * step_x))

            fg_r = fg_g = fg_b = 0
            fg_count = 0
            total_count = 0

            for py in range(y0, min(y1, work_size)):
                for px in range(x0, min(x1, work_size)):
                    total_count += 1
                    if not bg_mask[py][px]:
                        r, g, b = pixels[px, py]
                        fg_r += r
                        fg_g += g
                        fg_b += b
                        fg_count += 1

            if total_count == 0 or (fg_count / total_count) < min_cell_coverage:
                continue

            avg_r = fg_r // fg_count
            avg_g = fg_g // fg_count
            avg_b = fg_b // fg_count

            cx = origin_x + (col + 0.5) * cell_w
            cy = origin_y + (row + 0.5) * cell_h
            color_hex = f"#{avg_r:02x}{avg_g:02x}{avg_b:02x}"
            elements.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.2f}" fill="{color_hex}"/>'
            )

    return elements


# ---------------------------------------------------------------------------
# SVG Generators
# ---------------------------------------------------------------------------

def render_neofetch_svg(
    config: dict[str, Any],
    stats: dict[str, Any],
    now_utc: dt.datetime,
) -> str:
    theme = config["theme"]
    avatar_cfg = config["avatar"]
    profile_cfg = config["profile"]
    username = config["username"]
    display_name = config.get("displayName") or username
    host = config.get("host") or "github"

    width = 840
    height = 356

    avatar_path = ROOT / avatar_cfg["path"]
    dots = build_dot_matrix_svg_elements(
        image_path=avatar_path,
        origin_x=32,
        origin_y=72,
        box_size=252,
        grid_cols=int(avatar_cfg.get("gridCols", 36)),
        grid_rows=int(avatar_cfg.get("gridRows", 36)),
        bg_sat_max=float(avatar_cfg.get("bgSaturationMax", 0.18)),
        bg_val_min=float(avatar_cfg.get("bgValueMin", 0.78)),
        flood_fill_from_border=bool(avatar_cfg.get("floodFillFromBorder", True)),
        min_cell_coverage=float(avatar_cfg.get("minCellCoverage", 0.35)),
    )

    uptime_start = profile_cfg.get("uptimeStart", "auto")
    if uptime_start == "auto" or not uptime_start:
        uptime_start = stats["created_at"]
    uptime_str = format_uptime(uptime_start, now_utc)

    langs_str = " · ".join(stats["languages"]) if stats["languages"] else "N/A"
    gh_line_1 = f"{stats['public_repos']} repos · {stats['total_stars']} stars · {stats['followers']} followers"
    gh_line_2 = f"{stats['total_commits']:,} commits · {stats['total_contributions']:,} contribs/yr"

    rows: list[tuple[str, str]] = []
    if profile_cfg.get("os"):
        rows.append(("OS", str(profile_cfg["os"])))
    rows.append(("Uptime", uptime_str))
    rows.append(("Languages", langs_str))
    if profile_cfg.get("focus"):
        rows.append(("Focus", str(profile_cfg["focus"])))
    if profile_cfg.get("contact"):
        rows.append(("Contact", str(profile_cfg["contact"])))
    if profile_cfg.get("showRepoStats", False):
        rows.append(("GitHub", gh_line_1))
    rows.append(("Activity", gh_line_2))

    info_x = 324
    start_y = 122
    row_gap = 28

    row_svgs: list[str] = []
    for idx, (label, value) in enumerate(rows):
        y = start_y + idx * row_gap
        padded_key = f"{label:<10}"
        row_svgs.append(
            f'<text x="{info_x}" y="{y}" font-family="{FONT_STACK}" font-size="13.5" xml:space="preserve">'
            f'<tspan fill="{theme["key"]}" font-weight="700">{escape(padded_key)}</tspan>'
            f'<tspan fill="{theme["muted"]}">: </tspan>'
            f'<tspan fill="{theme["text"]}">{escape(value)}</tspan>'
            f"</text>"
        )

    # Classic 8-color Neofetch palette blocks
    palette_y = start_y + len(rows) * row_gap + 14
    palette_svgs: list[str] = []
    for i, col_hex in enumerate(theme["palette"][:8]):
        px = info_x + i * 32
        palette_svgs.append(
            f'<rect x="{px}" y="{palette_y}" width="26" height="14" rx="3" fill="{col_hex}"/>'
        )

    header_title = f"{display_name}@{host}"
    underline = "─" * max(24, len(header_title) + 12)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(display_name)} neofetch profile card">
  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" fill="{theme['bg']}" stroke="{theme['border']}"/>
  <!-- Terminal titlebar -->
  <path d="M 1 12 Q 1 1 12 1 L {width - 12} 1 Q {width - 1} 1 {width - 1} 12 L {width - 1} 34 L 1 34 Z" fill="{theme['panelBg']}"/>
  <line x1="1" y1="34.5" x2="{width - 1}" y2="34.5" stroke="{theme['border']}"/>
  <circle cx="20" cy="17.5" r="5.5" fill="#ff5f56"/>
  <circle cx="38" cy="17.5" r="5.5" fill="#ffbd2e"/>
  <circle cx="56" cy="17.5" r="5.5" fill="#27c93f"/>
  <text x="{width // 2}" y="21.5" text-anchor="middle" font-family="{FONT_STACK}" font-size="12" fill="{theme['muted']}">{escape(display_name)}@{escape(host)} — neofetch</text>

  <!-- Prompt line -->
  <text x="24" y="56" font-family="{FONT_STACK}" font-size="13" xml:space="preserve"><tspan fill="{theme['promptUser']}" font-weight="700">{escape(display_name)}@{escape(host)}</tspan><tspan fill="{theme['muted']}">:</tspan><tspan fill="{theme['promptPath']}" font-weight="700">~</tspan><tspan fill="{theme['muted']}">$ </tspan><tspan fill="{theme['text']}">neofetch</tspan></text>

  <!-- Left: Saturation-keyed Dot-Matrix Portrait -->
  <g id="dot-matrix-avatar">
    {"".join(dots)}
  </g>

  <!-- Right: Neofetch Info -->
  <text x="{info_x}" y="82" font-family="{FONT_STACK}" font-size="15" font-weight="700"><tspan fill="{theme['promptUser']}">{escape(display_name)}</tspan><tspan fill="{theme['muted']}">@</tspan><tspan fill="{theme['accent']}">{escape(host)}</tspan></text>
  <text x="{info_x}" y="97" font-family="{FONT_STACK}" font-size="12" fill="{theme['border']}">{underline}</text>
  {"".join(row_svgs)}

  <!-- Terminal Color Palette -->
  <g id="color-palette">
    {"".join(palette_svgs)}
  </g>
</svg>
"""


def render_button_svg(button: dict[str, Any], theme: dict[str, Any]) -> str:
    width = 268
    height = 56
    accent = button.get("accent") or theme["key"]
    label = button["label"]
    sublabel = button.get("sublabel") or ""

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(label)}">
  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="10" fill="{theme['panelBg']}" stroke="{theme['border']}"/>
  <rect x="12" y="13" width="4" height="30" rx="2" fill="{accent}"/>
  <text x="28" y="26" font-family="{FONT_STACK}" font-size="14" font-weight="700" fill="{theme['text']}">{escape(label)}</text>
  <text x="28" y="43" font-family="{FONT_STACK}" font-size="11.5" fill="{theme['muted']}">{escape(sublabel)}</text>
  <text x="{width - 18}" y="33" text-anchor="end" font-family="{FONT_STACK}" font-size="15" font-weight="700" fill="{accent}">&#8599;</text>
</svg>
"""


def render_contributions_svg(
    total: int,
    days: list[dict[str, Any]],
    theme: dict[str, Any],
    now_utc: dt.datetime,
) -> str:
    width = 840
    height = 192
    colors = theme["heatmap"]

    # Group days into Sunday-first weeks
    weeks: list[list[dict[str, Any] | None]] = []
    if days:
        first_date = dt.date.fromisoformat(days[0]["date"])
        # GitHub Sunday=0..Saturday=6; Python weekday() Mon=0..Sun=6
        start_dow = (first_date.weekday() + 1) % 7
        current_week: list[dict[str, Any] | None] = [None] * start_dow
        for d in days:
            current_week.append(d)
            if len(current_week) == 7:
                weeks.append(current_week)
                current_week = []
        if current_week:
            while len(current_week) < 7:
                current_week.append(None)
            weeks.append(current_week)

    # Keep at most the last 53 weeks
    weeks = weeks[-53:]
    num_weeks = max(len(weeks), 1)

    grid_left = 54
    grid_right_pad = 24
    usable_w = width - grid_left - grid_right_pad
    pitch = usable_w / num_weeks
    cell_size = max(8.0, min(11.5, pitch - 3.0))
    grid_top = 64

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    month_labels: list[str] = []
    last_month = None
    last_label_x = -999.0

    rects: list[str] = []
    for w_idx, week in enumerate(weeks):
        x = grid_left + w_idx * pitch
        # Check month label on first valid day of the week
        first_valid = next((d for d in week if d is not None), None)
        if first_valid:
            m_num = int(first_valid["date"][5:7])
            if m_num != last_month and (x - last_label_x) >= 34:
                month_labels.append(
                    f'<text x="{x:.1f}" y="{grid_top - 10}" font-family="{FONT_STACK}" '
                    f'font-size="11" fill="{theme["muted"]}">{month_names[m_num - 1]}</text>'
                )
                last_month = m_num
                last_label_x = x

        for d_idx, day in enumerate(week):
            if day is None:
                continue
            y = grid_top + d_idx * (cell_size + 3.0)
            level = day["level"]
            fill = colors[level]
            stroke_attr = f' stroke="{theme["border"]}" stroke-width="0.6"' if level == 0 else ""
            rects.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_size:.1f}" height="{cell_size:.1f}" '
                f'rx="2.5" fill="{fill}"{stroke_attr}/>'
            )

    weekday_labels = [(1, "Mon"), (3, "Wed"), (5, "Fri")]
    day_label_svgs = [
        f'<text x="{grid_left - 10}" y="{grid_top + idx * (cell_size + 3.0) + cell_size - 1:.1f}" '
        f'text-anchor="end" font-family="{FONT_STACK}" font-size="10.5" fill="{theme["muted"]}">{name}</text>'
        for idx, name in weekday_labels
    ]

    footer_y = height - 16
    legend_start_x = width - 160
    legend_cells = "".join(
        f'<rect x="{legend_start_x + 36 + i * 15}" y="{footer_y - 10}" width="11" height="11" rx="2.5" fill="{c}"/>'
        for i, c in enumerate(colors)
    )

    updated_str = now_utc.strftime("%Y-%m-%d UTC")

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="GitHub contribution heatmap">
  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" fill="{theme['bg']}" stroke="{theme['border']}"/>
  <text x="24" y="30" font-family="{FONT_STACK}" font-size="13" xml:space="preserve"><tspan fill="{theme['promptUser']}" font-weight="700">$</tspan><tspan fill="{theme['text']}"> gh contributions --last-year</tspan></text>
  <text x="{width - 24}" y="30" text-anchor="end" font-family="{FONT_STACK}" font-size="12.5" fill="{theme['accent']}" font-weight="700">{total:,} contributions in the last year</text>
  <line x1="24" y1="40.5" x2="{width - 24}" y2="40.5" stroke="{theme['border']}"/>

  <g id="month-labels">{"".join(month_labels)}</g>
  <g id="weekday-labels">{"".join(day_label_svgs)}</g>
  <g id="heatmap-cells">{"".join(rects)}</g>

  <text x="24" y="{footer_y}" font-family="{FONT_STACK}" font-size="10.5" fill="{theme['muted']}">Synced live · {updated_str}</text>
  <text x="{legend_start_x}" y="{footer_y}" font-family="{FONT_STACK}" font-size="10.5" fill="{theme['muted']}">Less</text>
  {legend_cells}
  <text x="{legend_start_x + 116}" y="{footer_y}" font-family="{FONT_STACK}" font-size="10.5" fill="{theme['muted']}">More</text>
</svg>
"""


# ---------------------------------------------------------------------------
# Write SVGs + Hash-Busted README
# ---------------------------------------------------------------------------

def write_svg_with_hash(path: Path, content: str) -> str:
    data = content.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()[:8]


def write_readme(
    neofetch_hash: str,
    buttons_with_hashes: list[tuple[dict[str, Any], str]],
    contributions_hash: str,
    username: str,
) -> None:
    btn_html_parts = []
    for btn, h in buttons_with_hashes:
        btn_id = btn["id"]
        url = escape(btn["url"], {'"': "&quot;"})
        label = escape(btn["label"], {'"': "&quot;"})
        btn_html_parts.append(
            f'  <a href="{url}"><img src="dist/{btn_id}.svg?v={h}" alt="{label}" width="268" /></a>'
        )
    buttons_block = "\n".join(btn_html_parts)

    readme = f"""<p align="center">
  <img src="dist/neofetch.svg?v={neofetch_hash}" alt="{escape(username)} neofetch card" width="840" />
</p>

<p align="center">
{buttons_block}
</p>

<p align="center">
  <img src="dist/contributions.svg?v={contributions_hash}" alt="{escape(username)} contribution heatmap" width="840" />
</p>
"""
    README_PATH.write_text(readme, encoding="utf-8")


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    username = config["username"]
    now_utc = dt.datetime.now(dt.timezone.utc)

    print(f"[1/4] Fetching live GitHub data for '{username}'...")
    user = fetch_user(username)
    repos = fetch_repos(username)
    total_commits = fetch_commit_count(username)
    total_contributions, contribution_days = fetch_contributions(username)

    total_stars = sum(int(r.get("stargazers_count", 0)) for r in repos)
    languages = extract_top_languages(
        repos,
        fallback=config["profile"].get("fallbackLanguages", []),
    )

    stats = {
        "created_at": user.get("created_at", now_utc.isoformat()),
        "followers": int(user.get("followers", 0)),
        "public_repos": int(user.get("public_repos", len(repos))),
        "total_stars": total_stars,
        "total_commits": total_commits,
        "total_contributions": total_contributions,
        "languages": languages,
    }
    print(f"      Live stats: {stats}")

    print("[2/4] Rendering neofetch card SVG...")
    neofetch_svg = render_neofetch_svg(config, stats, now_utc)
    neofetch_hash = write_svg_with_hash(DIST_DIR / "neofetch.svg", neofetch_svg)

    print("[3/4] Rendering link button SVGs...")
    buttons_with_hashes: list[tuple[dict[str, Any], str]] = []
    for btn in config["buttons"]:
        svg = render_button_svg(btn, config["theme"])
        h = write_svg_with_hash(DIST_DIR / f"{btn['id']}.svg", svg)
        buttons_with_hashes.append((btn, h))

    print("[4/4] Rendering contribution heatmap SVG & updating README.md...")
    contributions_svg = render_contributions_svg(
        total_contributions,
        contribution_days,
        config["theme"],
        now_utc,
    )
    contributions_hash = write_svg_with_hash(DIST_DIR / "contributions.svg", contributions_svg)

    write_readme(neofetch_hash, buttons_with_hashes, contributions_hash, username)
    print(
        f"Done! Hashes: neofetch={neofetch_hash}, "
        f"buttons={[h for _, h in buttons_with_hashes]}, "
        f"contributions={contributions_hash}"
    )


if __name__ == "__main__":
    main()
