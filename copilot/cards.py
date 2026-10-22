"""Visual cards for screen devices (Echo Show style), rendered with Pillow.

No club crests (they are trademarks): each team gets a coloured badge with its
initials. Cards are 1280x720 PNGs returned as MCP image content.
"""

from __future__ import annotations

import zlib
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
BG = (11, 18, 32)
PANEL = (24, 34, 52)
TEXT = (241, 245, 249)
MUTED = (148, 163, 184)
ACCENT = (56, 189, 248)
GOOD = (34, 197, 94)
BAD = (239, 68, 68)
TRACK = (51, 65, 85)
GOLD = (250, 204, 21)
SILVER = (203, 213, 225)
BRONZE = (217, 140, 82)
EDGE = (39, 52, 77)
BG_TOP = (17, 28, 52)
ACCENT2 = (30, 107, 255)
FONTS = Path(__file__).resolve().parent / "assets"


@lru_cache(maxsize=32)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / ("Inter-Bold.ttf" if bold else "Inter-Regular.ttf")), size)


def _hex(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def _shade(c: tuple[int, int, int], k: float) -> tuple[int, int, int]:
    """k > 0 mixes toward white, k < 0 toward black."""
    t = 255 if k > 0 else 0
    return tuple(round(v + (t - v) * abs(k)) for v in c)


def _canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """Night-sky background: vertical gradient, a soft glow and the brand accent line on top."""
    grad = Image.linear_gradient("L").resize((W, H))
    img = Image.composite(Image.new("RGB", (W, H), BG), Image.new("RGB", (W, H), BG_TOP), grad)
    glow = Image.radial_gradient("L").resize((900, 900))
    glow = glow.point(lambda v: max(0, 70 - v // 3))  # bright centre, fades out
    img.paste(Image.new("RGB", (900, 900), (24, 64, 120)), (W - 520, -560), glow)
    accent = Image.linear_gradient("L").rotate(90, expand=True).resize((W, 6))
    img.paste(Image.composite(Image.new("RGB", (W, 6), ACCENT2), Image.new("RGB", (W, 6), (0, 202, 255)),
                              accent), (0, 0))
    return img, ImageDraw.Draw(img)


def _badge(d: ImageDraw.ImageDraw, cx: int, cy: int, r: int, short: str, color: str) -> None:
    """Team badge: a smooth (supersampled) disc with a light-to-dark sheen, a thin ring and the initials."""
    k = 4
    size = 2 * (r + 4) * k
    base = _hex(color)
    grad = Image.linear_gradient("L").resize((size, size))
    disc = Image.composite(Image.new("RGB", (size, size), _shade(base, -0.28)),
                           Image.new("RGB", (size, size), _shade(base, 0.22)), grad)
    mask = Image.new("L", (size, size), 0)
    md = ImageDraw.Draw(mask)
    o = 4 * k
    md.ellipse((o, o, size - o, size - o), fill=255)
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    shadow = Image.new("L", (size, size), 0)
    ImageDraw.Draw(shadow).ellipse((o, o + 3 * k, size - o, size - o + 3 * k), fill=110)
    layer.paste((0, 0, 0, 255), (0, 0), shadow)
    layer.paste(disc, (0, 0), mask)
    ld = ImageDraw.Draw(layer)
    ld.ellipse((o, o, size - o, size - o), outline=(255, 255, 255, 230), width=max(2, r // 14) * k)
    ld.text((size / 2, size / 2), short, font=_font(int(r * 0.62) * k, True), fill=TEXT, anchor="mm")
    small = layer.resize((size // k, size // k), Image.LANCZOS)
    d._image.paste(small, (cx - size // k // 2, cy - size // k // 2), small)


_GUEST_COLOURS = ("#2563eb", "#d97706", "#16a34a", "#e11d48", "#7c3aed", "#0891b2", "#db2777", "#65a30d")


def _team(teams: dict, name: str, taken: set | None = None) -> dict:
    """Badge info; a followed team that isn't in today's data gets initials and a stable colour
    (different from the colours in `taken`, so two such teams on one card never look alike)."""
    if name in teams:
        return teams[name]
    words = [w for w in name.replace("-", " ").split() if w[:1].isalnum()]
    short = "".join(w[0] for w in words[:3]).upper() if len(words) > 1 else name[:3].upper()
    if taken is None:
        colour = _GUEST_COLOURS[zlib.crc32(name.lower().encode()) % len(_GUEST_COLOURS)]
    else:  # in order of appearance: the palette is arranged so neighbours look nothing alike
        colour = _GUEST_COLOURS[len(taken) % len(_GUEST_COLOURS)]
        taken.add(colour)
    return {"short": short, "color": colour}


def _fit(d: ImageDraw.ImageDraw, text: str, font, width: int) -> str:
    if d.textlength(text, font=font) <= width:
        return text
    while text and d.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def _shrink(d: ImageDraw.ImageDraw, text: str, size: int, bold: bool, width: int, min_size: int = 18):
    """Largest font (down to min_size) that fits `width`; only then truncate with an ellipsis."""
    for s in range(size, min_size - 1, -2):
        if d.textlength(text, font=_font(s, bold)) <= width:
            return _font(s, bold), text
    f = _font(min_size, bold)
    return f, _fit(d, text, f, width)


def _png(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def match_card(insight: dict, teams: dict, household_note: str = "") -> bytes:
    """Teams, status/score, market fair probabilities as bars, model xG and likely scores."""
    img, d = _canvas()
    home, away = insight["match"].split(" vs ")
    d.text((48, 48), f"{insight['league']}  ·  {insight['kickoff']}", font=_font(30), fill=MUTED, anchor="ls")
    status = insight["status"].upper() if insight["status"] != "finished" else "FULL TIME"
    sw = d.textlength(status, font=_font(26, True)) + 40
    d.rounded_rectangle((W - 48 - sw, 18, W - 48, 62), radius=22, fill=ACCENT if status != "FULL TIME" else GOOD)
    d.text((W - 48 - sw / 2, 40), status, font=_font(26, True), fill=BG, anchor="mm")

    for cx, name in ((280, home), (W - 280, away)):
        _badge(d, cx, 170, 82, teams[name]["short"], teams[name]["color"])
        f_name, shown = _shrink(d, name, 38, True, 440, 24)
        d.text((cx, 292), shown, font=f_name, fill=TEXT, anchor="mm")
    centre = insight.get("score", "vs").replace("-", " - ")
    d.text((W / 2, 170), centre, font=_font(84 if "score" in insight else 56, True), fill=TEXT, anchor="mm")

    # Market fair probabilities
    f = insight["market_fair_probability"]
    d.rounded_rectangle((48, 340, W - 48, 520), radius=24, fill=PANEL, outline=EDGE, width=2)
    d.text((80, 382), "Fair chances (market, no bookmaker margin)", font=_font(28, True), fill=TEXT, anchor="ls")
    cols = ((home, f["home"], _hex(teams[home]["color"])), ("Draw", f["draw"], (100, 116, 139)),
            (away, f["away"], _hex(teams[away]["color"])))
    top = max(f["home"], f["draw"], f["away"])
    cw = (W - 160 - 2 * 40) / 3
    for i, (label, p, colour) in enumerate(cols):
        x = 80 + i * (cw + 40)
        f_l, shown = _shrink(d, label, 26, False, cw - 110, 16)
        d.text((x, 440), shown, font=f_l, fill=MUTED, anchor="ls")
        d.text((x + cw, 440), f"{p * 100:.0f}%", font=_font(34, True), fill=GOLD if p == top else TEXT, anchor="rs")
        d.rounded_rectangle((x, 462, x + cw, 482), radius=10, fill=TRACK)
        d.rounded_rectangle((x, 462, x + max(20, cw * p), 482), radius=10, fill=_shade(colour, 0.1))

    m = insight["model"]
    d.rounded_rectangle((48, 548, W - 48, 690), radius=24, fill=PANEL, outline=EDGE, width=2)
    d.text((80, 592), "Our model", font=_font(28, True), fill=TEXT, anchor="ls")
    xg = f"Expected goals  {m['expected_goals'][0]:.1f} – {m['expected_goals'][1]:.1f}"
    scores = "Likely scores  " + "   ".join(f"{s['score']} ({s['probability'] * 100:.0f}%)"
                                         for s in m["most_likely_scores"])
    d.text((80, 640), xg, font=_font(28), fill=TEXT, anchor="ls")
    d.text((80, 676), scores, font=_font(26), fill=MUTED, anchor="ls")
    over = f.get("over_2_5", m["over_2_5"])
    d.text((W - 80, 640), f"Over 2.5 goals {over * 100:.0f}%", font=_font(28, True), fill=TEXT, anchor="rs")
    if household_note:
        d.text((W - 80, 676), _fit(d, household_note, _font(24), 520), font=_font(24), fill=ACCENT, anchor="rs")
    return _png(img)


def plan_card(plan: list[dict], teams: dict, now: str) -> bytes:
    """Tonight's watch plan: one row per match with time, teams and why."""
    img, d = _canvas()
    d.text((48, 70), "Today's match plan", font=_font(44, True), fill=TEXT, anchor="ls")
    d.text((W - 48, 70), f"now {now}", font=_font(28), fill=MUTED, anchor="rs")
    d.text((48, 112), "Picked for your household: teams you follow first, then the best games left.",
           font=_font(26), fill=MUTED, anchor="ls")
    if not plan:
        d.text((W / 2, 400), "Nothing left to start today", font=_font(40, True), fill=MUTED, anchor="mm")
    for i, p in enumerate(plan[:4]):
        y = 150 + i * 138
        d.rounded_rectangle((48, y, W - 48, y + 122), radius=22, fill=PANEL, outline=EDGE, width=2)
        home, away = p["match"].split(" vs ")
        _badge(d, 104, y + 61, 30, teams[home]["short"], teams[home]["color"])
        _badge(d, 174, y + 61, 30, teams[away]["short"], teams[away]["color"])
        f_m, shown = _shrink(d, p["match"], 34, True, 760, 22)
        d.text((230, y + 48), shown, font=f_m, fill=TEXT, anchor="lm")
        d.text((230, y + 90), _fit(d, f"{p['league']} · {p['why']}", _font(26), 760), font=_font(26), fill=ACCENT,
               anchor="lm")
        d.text((W - 80, y + 61), p["kickoff"], font=_font(48, True), fill=TEXT, anchor="rm")
    return _png(img)


def results_card(finished: list[dict], settled: list[dict], teams: dict, now: str,
                 reminders: tuple[str, ...] = ()) -> bytes:
    """What happened while the clock moved: final scores and family predictions settled."""
    img, d = _canvas()
    d.text((48, 70), "Full-time scores", font=_font(44, True), fill=TEXT, anchor="ls")
    d.text((W - 48, 70), f"now {now}", font=_font(28), fill=MUTED, anchor="rs")
    rows = finished[:7]
    for i, f in enumerate(rows):
        y = 100 + i * 74
        d.rounded_rectangle((48, y, 820, y + 62), radius=16, fill=PANEL, outline=EDGE, width=2)
        home, away = f["match"].split(" vs ")
        _badge(d, 84, y + 31, 22, teams[home]["short"], teams[home]["color"])
        f_h, shown = _shrink(d, home, 26, True, 270, 18)
        d.text((118, y + 31), shown, font=f_h, fill=TEXT, anchor="lm")
        d.text((470, y + 31), f.get("score", "–").replace("-", " - "), font=_font(32, True), fill=TEXT, anchor="mm")
        f_a, shown = _shrink(d, away, 26, True, 250, 18)
        d.text((782, y + 31), shown, font=f_a, fill=TEXT, anchor="rm")
    if len(finished) > len(rows):
        d.text((434, H - 40), f"+ {len(finished) - len(rows)} more finished", font=_font(24), fill=MUTED, anchor="mm")
    d.rounded_rectangle((850, 100, W - 48, H - 40), radius=22, fill=PANEL, outline=EDGE, width=2)
    d.text((878, 144), "Family picks", font=_font(30, True), fill=TEXT, anchor="ls")
    if not settled:
        d.text((878, 196), "None settled now", font=_font(24), fill=MUTED, anchor="ls")
    for i, s in enumerate(settled[:5]):
        y = 196 + i * 66
        d.ellipse((878, y - 14, 906, y + 14), fill=GOOD if s["correct"] else BAD)
        d.text((920, y - 4), s["member"], font=_font(26, True), fill=TEXT, anchor="ls")
        d.text((920, y + 24), _fit(d, s["pick"], _font(22), 290), font=_font(22), fill=MUTED, anchor="ls")
    if reminders:  # what the household asked to be told, e.g. the half-time score
        y0 = H - 40 - 32 * min(len(reminders), 3) - 52
        d.text((878, y0), "Reminders", font=_font(26, True), fill=ACCENT, anchor="ls")
        for i, r in enumerate(reminders[:3]):
            d.text((878, y0 + 36 + i * 32), _fit(d, r, _font(20), 330), font=_font(20), fill=TEXT, anchor="ls")
    return _png(img)


def scoreboard_card(board: list[dict], title: str = "Family prediction league",
                    champions: tuple[str, ...] = ()) -> bytes:
    img, d = _canvas()
    d.text((48, 70), title, font=_font(44, True), fill=TEXT, anchor="ls")
    d.text((48, 112), "Right picks vs. what the market expected — who really beats the market?",
           font=_font(26), fill=MUTED, anchor="ls")
    heads = (("Member", 80, "ls"), ("Right", 560, "rs"), ("Market expected", 860, "rs"), ("Beat market by", 1200, "rs"))
    for text, x, anchor in heads:
        d.text((x, 180), text, font=_font(24, True), fill=MUTED, anchor=anchor)
    if champions:
        top = 230 + len(board[:6]) * 78
        if top < H - 120:  # room left: a headline in the middle of the confetti
            names = " & ".join(champions)
            line = f"{names} win{'s' if len(champions) == 1 else ''} the family league!"
            f_c, line = _shrink(d, line, 50, True, W - 200, 26)
            cy = (top + H) // 2
            tw = d.textlength(line, font=f_c)
            _confetti(d, top, (W / 2 - tw / 2 - 30, cy - 45, W / 2 + tw / 2 + 30, cy + 45))
            d.text((W / 2, cy), line, font=f_c, fill=GOLD, anchor="mm")
        else:
            _confetti(d, top)
        _trophy(d, W - 120, 78)
    if not board:
        d.text((W / 2, 400), "No predictions yet", font=_font(40, True), fill=MUTED, anchor="mm")
    for i, b in enumerate(board[:6]):
        y = 220 + i * 78
        champ = b["member"] in champions
        d.rounded_rectangle((48, y, W - 48, y + 64), radius=18, fill=(66, 52, 10) if champ else PANEL,
                            outline=GOLD if champ else EDGE, width=3 if champ else 2)
        cy = y + 32
        medal = (GOLD, SILVER, BRONZE)[i] if i < 3 and board[i]["settled"] else TRACK
        d.ellipse((72, cy - 19, 110, cy + 19), fill=medal)
        d.text((91, cy + 1), str(i + 1), font=_font(22, True), fill=BG if medal != TRACK else TEXT, anchor="mm")
        d.text((128, cy), b["member"], font=_font(32, True), fill=GOLD if champ else TEXT, anchor="lm")
        if champ:
            nw = d.textlength(b["member"], font=_font(32, True))
            d.rounded_rectangle((148 + nw, cy - 16, 148 + nw + 150, cy + 16), radius=16, fill=GOLD)
            d.text((148 + nw + 75, cy), "CHAMPION", font=_font(18, True), fill=BG, anchor="mm")
        d.text((560, cy), f"{b['correct']}/{b['settled']}", font=_font(32, True), fill=TEXT, anchor="rm")
        d.text((860, cy), f"{b['expected_by_market']:.1f}", font=_font(30), fill=MUTED, anchor="rm")
        edge = round(b["picks_above_market_expectation"], 1) + 0.0  # no "-0.0"
        colour = GOOD if edge > 0 else BAD if edge < 0 else MUTED
        d.text((1200, cy), f"{edge:+.1f}" if edge else "0.0", font=_font(34, True), fill=colour, anchor="rm")
    return _png(img)


def _status_tag(d: ImageDraw.ImageDraw, x: int, cy: int, item: dict) -> None:
    """Right-aligned at x: score for finished, LIVE pill, or the kick-off time."""
    if item["status"] == "finished":
        d.text((x, cy), item.get("score", "").replace("-", " - "), font=_font(28, True), fill=TEXT, anchor="rm")
    elif item["status"] == "live":
        d.rounded_rectangle((x - 78, cy - 17, x, cy + 17), radius=17, fill=BAD)
        d.text((x - 39, cy), "LIVE", font=_font(20, True), fill=TEXT, anchor="mm")
    else:
        d.text((x, cy), item["kickoff"], font=_font(28, True), fill=ACCENT, anchor="rm")


def matches_card(items: list[dict], teams: dict, now: str, title: str = "Today's matches") -> bytes:
    """A compact list: live first, then still to start, then full time. Two columns of 7."""
    img, d = _canvas()
    d.text((48, 70), title, font=_font(44, True), fill=TEXT, anchor="ls")
    d.text((W - 48, 70), f"now {now}", font=_font(28), fill=MUTED, anchor="rs")
    order = {"live": 0, "upcoming": 1, "finished": 2}
    rows = sorted(items, key=lambda i: (order.get(i["status"], 3), i["kickoff"]))
    if not rows:
        d.text((W / 2, 400), "No matches found", font=_font(40, True), fill=MUTED, anchor="mm")
    per_col, shown = 7, rows[:14]
    two = len(shown) > per_col
    col_w = (W - 96 - 24) // 2 if two else W - 96
    for i, it in enumerate(shown):
        col, row = divmod(i, per_col)
        x0, y = 48 + col * (col_w + 24), 104 + row * 80
        d.rounded_rectangle((x0, y, x0 + col_w, y + 68), radius=16, fill=PANEL, outline=EDGE, width=2)
        home, away = it["match"].split(" vs ")
        cy = y + 34
        _badge(d, x0 + 34, cy, 20, teams[home]["short"], teams[home]["color"])
        _badge(d, x0 + 80, cy, 20, teams[away]["short"], teams[away]["color"])
        f_m, txt = _shrink(d, it["match"], 26, True, col_w - 230, 16)
        d.text((x0 + 114, y + 25), txt, font=f_m, fill=TEXT, anchor="lm")
        d.text((x0 + 114, y + 51), _fit(d, it["league"], _font(18), col_w - 230), font=_font(18), fill=MUTED,
               anchor="lm")
        _status_tag(d, x0 + col_w - 20, cy, it)
    if len(rows) > len(shown):
        d.text((W / 2, H - 22), f"+ {len(rows) - len(shown)} more", font=_font(22), fill=MUTED, anchor="mm")
    return _png(img)


def prediction_card(saved: dict, family: list[dict], teams: dict) -> bytes:
    """The prediction just saved (big), and every saved family prediction on the right."""
    img, d = _canvas()
    d.text((48, 70), "Prediction saved", font=_font(44, True), fill=TEXT, anchor="ls")
    d.rounded_rectangle((48, 100, 760, H - 40), radius=24, fill=PANEL, outline=EDGE, width=2)
    home, away = saved["match"].split(" vs ")
    _badge(d, 200, 215, 70, teams[home]["short"], teams[home]["color"])
    _badge(d, 608, 215, 70, teams[away]["short"], teams[away]["color"])
    d.text((404, 215), "vs", font=_font(40, True), fill=MUTED, anchor="mm")
    f_m, txt = _shrink(d, saved["match"], 30, True, 640, 18)
    d.text((404, 318), txt, font=f_m, fill=MUTED, anchor="mm")
    f_p, txt = _shrink(d, f"{saved['member']}: {saved['pick']}", 46, True, 640, 24)
    d.text((404, 392), txt, font=f_p, fill=TEXT, anchor="mm")
    p = saved["market_probability"]
    d.text((88, 480), "Market's fair chance", font=_font(26), fill=MUTED, anchor="ls")
    d.text((720, 480), f"{p * 100:.0f}%", font=_font(34, True), fill=TEXT, anchor="rs")
    d.rounded_rectangle((88, 500, 720, 524), radius=12, fill=TRACK)
    d.rounded_rectangle((88, 500, 88 + max(24, 632 * p), 524), radius=12, fill=ACCENT)
    if saved.get("confidence_stated"):
        d.text((88, 580), f"{saved['member']} says {saved['confidence'] * 100:.0f}% sure", font=_font(26),
               fill=TEXT, anchor="ls")
    d.text((88, 640), "Settles automatically after the final whistle", font=_font(22), fill=MUTED, anchor="ls")

    d.rounded_rectangle((790, 100, W - 48, H - 40), radius=24, fill=PANEL, outline=EDGE, width=2)
    d.text((818, 146), "Family predictions", font=_font(30, True), fill=TEXT, anchor="ls")
    colors = {"pending": ACCENT, "right": GOOD, "wrong": BAD}
    for i, f in enumerate(family[-7:]):
        y = 196 + i * 66
        d.ellipse((818, y - 12, 842, y + 12), fill=colors[f["state"]])
        d.text((856, y - 4), _fit(d, f"{f['member']}: {f['pick']}", _font(24, True), 360), font=_font(24, True),
               fill=TEXT, anchor="ls")
        d.text((856, y + 24), _fit(d, f["match"], _font(20), 360), font=_font(20), fill=MUTED, anchor="ls")
    return _png(img)


def watchlist_card(entries: list[dict], teams: dict, now: str) -> bytes:
    """Teams the household follows and their match of the day."""
    img, d = _canvas()
    d.text((48, 70), "Teams you follow", font=_font(44, True), fill=TEXT, anchor="ls")
    d.text((W - 48, 70), f"now {now}", font=_font(28), fill=MUTED, anchor="rs")
    d.text((48, 112), "Remembered across sessions. Their matches always make the plan.", font=_font(26),
           fill=MUTED, anchor="ls")
    if not entries:
        d.text((W / 2, 400), "Not following any team yet", font=_font(40, True), fill=MUTED, anchor="mm")
    entries = sorted(entries, key=lambda e: "game" not in e)  # teams playing today first
    n = min(len(entries), 5)
    step = 138 if n <= 4 else 110
    taken: set = set()
    for i, e in enumerate(entries[:5]):
        y = 150 + i * step
        d.rounded_rectangle((48, y, W - 48, y + step - 16), radius=22, fill=PANEL, outline=EDGE, width=2)
        t = _team(teams, e["team"], taken)
        cy = y + (step - 16) // 2
        _badge(d, 118, cy, 44 if step > 120 else 36, t["short"], t["color"])
        f_t, txt = _shrink(d, e["team"], 38 if step > 120 else 32, True, 600, 22)
        d.text((190, cy - 17), txt, font=f_t, fill=TEXT, anchor="lm")
        g = e.get("game")
        sub = f"{g['match']} · {g['league']}" if g else "No match on this matchday · remembered"
        d.text((190, cy + 27), _fit(d, sub, _font(24), 760), font=_font(24), fill=MUTED, anchor="lm")
        if g:
            _status_tag(d, W - 80, cy, g)
    return _png(img)


def _confetti(d: ImageDraw.ImageDraw, top: int, keep_clear: tuple = (0, 0, 0, 0)) -> None:
    """Fixed sprinkle of confetti in the empty lower part of the champion card (same every time)."""
    import random
    rnd = random.Random(7)
    colours = (GOLD, ACCENT, GOOD, (244, 114, 182), (167, 139, 250))
    for _ in range(70 if top < H - 80 else 0):
        x, y = rnd.randint(40, W - 40), rnd.randint(top, H - 20)
        w, h = rnd.randint(6, 14), rnd.randint(3, 6)
        c = rnd.choice(colours)
        if keep_clear[0] - 14 <= x <= keep_clear[2] and keep_clear[1] - 6 <= y <= keep_clear[3]:
            continue
        if rnd.random() < 0.3:
            d.ellipse((x, y, x + w // 2 + 3, y + w // 2 + 3), fill=c)
        else:
            d.polygon([(x, y), (x + w, y + rnd.randint(-4, 4)), (x + w, y + h), (x, y + h)], fill=c)


def _trophy(d: ImageDraw.ImageDraw, cx: int, cy: int) -> None:
    """A simple gold cup drawn with shapes (Pillow has no colour emoji)."""
    d.pieslice((cx - 44, cy - 70, cx + 44, cy + 20), 0, 180, fill=GOLD)
    d.rectangle((cx - 44, cy - 50, cx + 44, cy - 25), fill=GOLD)
    for side in (-1, 1):
        x = cx + side * 50
        d.arc((x - 18, cy - 50, x + 18, cy - 10), 270 if side > 0 else 90, 90 if side > 0 else 270, fill=GOLD, width=7)
    d.rectangle((cx - 7, cy + 18, cx + 7, cy + 40), fill=GOLD)
    d.rounded_rectangle((cx - 32, cy + 38, cx + 32, cy + 54), radius=5, fill=GOLD)


def reminders_card(reminders: list[str], ds, now: str) -> bytes:
    """Only reminders fired (e.g. "Half-time in Paris FC vs Rennes: 2-1"): show them big."""
    img, d = _canvas()
    d.text((48, 70), "Reminder", font=_font(44, True), fill=TEXT, anchor="ls")
    d.text((W - 48, 70), f"now {now}", font=_font(28), fill=MUTED, anchor="rs")
    rows = reminders[:3]
    h = (H - 140) // max(1, len(rows)) - 20
    for i, text in enumerate(rows):
        y = 110 + i * (h + 20)
        d.rounded_rectangle((48, y, W - 48, y + h), radius=24, fill=PANEL, outline=EDGE, width=2)
        label, _, score = text.partition(": ")
        m = next((m for m in ds.matches if m.label() in label), None)
        cy = y + h // 2
        if m is not None:
            heading = label.replace(m.label(), "").replace(" in ", "").strip() or "Heads up"
            r = min(70, h // 3)
            _badge(d, 300, cy, r, ds.teams[m.home]["short"], ds.teams[m.home]["color"])
            _badge(d, W - 300, cy, r, ds.teams[m.away]["short"], ds.teams[m.away]["color"])
            d.text((W / 2, cy - h // 4), heading.upper(), font=_font(28, True), fill=ACCENT, anchor="mm")
            mid = score.replace("-", " - ") if score else "vs"
            d.text((W / 2, cy + 6), mid, font=_font(min(96, h // 3), True), fill=TEXT, anchor="mm")
            f_m, txt = _shrink(d, m.label(), 30, True, 700, 18)
            d.text((W / 2, cy + h // 4 + 10), txt, font=f_m, fill=MUTED, anchor="mm")
        else:
            f_t, txt = _shrink(d, text, 40, True, W - 160, 20)
            d.text((W / 2, cy), txt, font=f_t, fill=TEXT, anchor="mm")
    return _png(img)


def leagues_card(counts: dict, selected: list[str], title: str, subtitle: str) -> bytes:
    """Today's leagues as big tiles (match count each); the household's ones lit up."""
    img, d = _canvas()
    d.text((48, 70), title, font=_font(44, True), fill=TEXT, anchor="ls")
    d.text((48, 112), _fit(d, subtitle, _font(26), W - 96), font=_font(26), fill=MUTED, anchor="ls")
    items = sorted(counts.items(), key=lambda kv: (kv[0] not in selected, -kv[1], kv[0]))
    cols, tw, th, gap = 3, (W - 96 - 2 * 24) // 3, 150, 24
    for i, (lg, n) in enumerate(items[:9]):
        r, c = divmod(i, cols)
        x, y = 48 + c * (tw + gap), 150 + r * (th + gap)
        on = lg in selected
        d.rounded_rectangle((x, y, x + tw, y + th), radius=22, fill=(12, 58, 82) if on else PANEL,
                            outline=ACCENT if on else EDGE, width=4)
        f_l, txt = _shrink(d, lg, 34, True, tw - 48, 20)
        d.text((x + 24, y + 56), txt, font=f_l, fill=TEXT, anchor="lm")
        d.text((x + 24, y + 108), f"{n} match{'es' if n != 1 else ''} today", font=_font(24), fill=MUTED, anchor="lm")
        if on:
            d.ellipse((x + tw - 52, y + 22, x + tw - 22, y + 52), fill=ACCENT)
            d.line((x + tw - 45, y + 37, x + tw - 39, y + 44, x + tw - 28, y + 30), fill=BG, width=4)
    return _png(img)


def predictions_card(preds: list[dict], teams: dict, now: str, title: str = "Family predictions") -> bytes:
    """Who picked what, in which match, and where each pick stands (to play / live / right / wrong)."""
    img, d = _canvas()
    d.text((48, 70), title, font=_font(44, True), fill=TEXT, anchor="ls")
    d.text((W - 48, 70), f"now {now}", font=_font(28), fill=MUTED, anchor="rs")
    if not preds:
        d.text((W / 2, 400), "No predictions yet", font=_font(40, True), fill=MUTED, anchor="mm")
    rows = preds[:7]
    for i, p in enumerate(rows):
        y = 100 + i * 80
        d.rounded_rectangle((48, y, W - 48, y + 68), radius=16, fill=PANEL, outline=EDGE, width=2)
        cy = y + 34
        home, away = p["match"].split(" vs ")
        _badge(d, 84, cy, 20, teams[home]["short"], teams[home]["color"])
        _badge(d, 130, cy, 20, teams[away]["short"], teams[away]["color"])
        f_w, txt = _shrink(d, f"{p['member']}: {p['pick']}", 28, True, 560, 18)
        d.text((166, y + 24), txt, font=f_w, fill=TEXT, anchor="lm")
        d.text((166, y + 52), _fit(d, f"{p['match']} · {p['kickoff']}", _font(20), 600), font=_font(20), fill=MUTED,
               anchor="lm")
        if p["state"] in ("right", "wrong"):
            ok = p["state"] == "right"
            label = ("RIGHT" if ok else "WRONG") + (f"  {p['score']}" if p.get("score") else "")
            colour = GOOD if ok else BAD
        elif p["match_status"] == "live":
            label, colour = "LIVE", BAD
        else:
            label, colour = f"KICK-OFF {p['kickoff']}", TRACK
        tw = d.textlength(label, font=_font(22, True)) + 36
        d.rounded_rectangle((W - 80 - tw, cy - 19, W - 80, cy + 19), radius=19, fill=colour)
        d.text((W - 80 - tw / 2, cy), label, font=_font(22, True), fill=TEXT, anchor="mm")
    if len(preds) > len(rows):
        d.text((W / 2, H - 22), f"+ {len(preds) - len(rows)} more", font=_font(22), fill=MUTED, anchor="mm")
    return _png(img)


def teams_card(leagues: list[str], teams: list[str], team_info: dict, followed: list[str]) -> bytes:
    """Onboarding step 2: every team of the chosen leagues playing today, as badges to pick from."""
    img, d = _canvas()
    d.text((48, 70), "Pick a favourite team", font=_font(44, True), fill=TEXT, anchor="ls")
    d.text((48, 112), _fit(d, "Playing today in " + " · ".join(leagues), _font(26), W - 96), font=_font(26),
           fill=MUTED, anchor="ls")
    cols = 4
    rows = max(1, -(-min(len(teams), 16) // cols))
    tw, gap = (W - 96 - (cols - 1) * 20) // cols, 20
    th = min(110, (H - 160 - (rows - 1) * 16) // rows)
    rad = min(32, th // 2 - 12)
    # one font size for every name (the smallest any of them needs), so the grid reads evenly
    size = min((_shrink(d, t, 26, True, tw - 2 * rad - 48, 18)[0].size for t in teams[:16]), default=26)
    for i, t in enumerate(teams[:16]):
        r, c = divmod(i, cols)
        x, y = 48 + c * (tw + gap), 150 + r * (th + 16)
        on = t in followed
        d.rounded_rectangle((x, y, x + tw, y + th), radius=18, fill=(12, 58, 82) if on else PANEL,
                            outline=ACCENT if on else EDGE, width=3)
        _badge(d, x + 18 + rad, y + th // 2, rad, team_info[t]["short"], team_info[t]["color"])
        f_t, txt = _font(size, True), _fit(d, t, _font(size, True), tw - 2 * rad - 48)
        d.text((x + 2 * rad + 32, y + th // 2), txt, font=f_t, fill=TEXT, anchor="lm")
    if len(teams) > 16:
        d.text((W / 2, H - 20), f"+ {len(teams) - 16} more", font=_font(22), fill=MUTED, anchor="mm")
    return _png(img)


def help_card(examples: list[dict], followed: tuple[str, ...] = ()) -> bytes:
    """Things you can ask: what it does + the exact sentence to say."""
    img, d = _canvas()
    d.text((48, 70), "Things you can ask", font=_font(44, True), fill=TEXT, anchor="ls")
    sub = "Just say it — or tap a suggestion below the screen."
    if followed:
        lead = "Following " + (", ".join(followed[:-1]) + " & " + followed[-1] if len(followed) > 1 else followed[0])
        lead = _fit(d, lead, _font(26, True), W - 96)
        d.text((48, 112), lead, font=_font(26, True), fill=GOOD, anchor="ls")
        lw = d.textlength(lead + "   ", font=_font(26, True))
        if lw + d.textlength(sub, font=_font(26)) <= W - 96:  # the hint only if it fits after the teams
            d.text((48 + lw, 112), sub, font=_font(26), fill=MUTED, anchor="ls")
    else:
        d.text((48, 112), sub, font=_font(26), fill=MUTED, anchor="ls")
    cols, gap = 2, 24
    tw = (W - 96 - gap) // cols
    for i, e in enumerate(examples[:6]):
        r, c = divmod(i, cols)
        x, y = 48 + c * (tw + gap), 150 + r * 180
        d.rounded_rectangle((x, y, x + tw, y + 160), radius=22, fill=PANEL, outline=EDGE, width=2)
        d.text((x + 28, y + 46), e["what"].upper(), font=_font(22, True), fill=ACCENT, anchor="lm")
        f_q, txt = _shrink(d, f"“{e['say_this']}”", 32, True, tw - 56, 18)
        d.text((x + 28, y + 104), txt, font=f_q, fill=TEXT, anchor="lm")
    return _png(img)


def ranking_card(ranking: list[dict], teams: dict, now: str, title: str, unit: str = "") -> bytes:
    """Top matches for one question (most goals, most even, biggest favourite, derbies), #1 in gold."""
    img, d = _canvas()
    d.text((48, 70), title, font=_font(44, True), fill=TEXT, anchor="ls")
    d.text((W - 48, 70), f"now {now}", font=_font(28), fill=MUTED, anchor="rs")
    is_derby = bool(ranking) and ranking[0].get("derby") == ranking[0]["value"]
    sub = ("Famous rivalries on this matchday, in kick-off order." if is_derby else
           f"{unit[:1].upper() + unit[1:]}, from the market's fair chances (bookmaker margin removed).")
    d.text((48, 112), _fit(d, sub, _font(24), W - 96), font=_font(24), fill=MUTED, anchor="ls")
    if not ranking:
        d.text((W / 2, 400), "Nothing to rank right now", font=_font(40, True), fill=MUTED, anchor="mm")
    for i, r in enumerate(ranking[:5]):
        y, h = 140 + i * 114, 102
        first = i == 0
        d.rounded_rectangle((48, y, W - 48, y + h), radius=20, fill=(52, 42, 12) if first else PANEL,
                            outline=GOLD if first else EDGE, width=3 if first else 2)
        cy = y + h // 2
        d.ellipse((70, cy - 20, 110, cy + 20), fill=GOLD if first else TRACK)
        d.text((90, cy + 1), str(i + 1), font=_font(22, True), fill=BG if first else TEXT, anchor="mm")
        home, away = r["match"].split(" vs ")
        _badge(d, 156, cy, 28, teams[home]["short"], teams[home]["color"])
        _badge(d, 220, cy, 28, teams[away]["short"], teams[away]["color"])
        f_m, txt = _shrink(d, r["match"], 32, True, 600, 20)
        d.text((272, cy - 16), txt, font=f_m, fill=TEXT, anchor="lm")
        when = "LIVE" if r["status"] == "live" else r["kickoff"]
        line = f"{r['league']} · {when}" + (f" · {r['derby']}" if r.get("derby") and not is_derby else "")
        d.text((272, cy + 22), _fit(d, line, _font(22), 600), font=_font(22),
               fill=GOLD if r.get("derby") and not is_derby else ACCENT, anchor="lm")
        right = W - 80
        if is_derby:
            f_v, val = _shrink(d, r["value"], 30, True, 330, 18)
            d.text((right, cy), val, font=f_v, fill=GOLD if first else TEXT, anchor="rm")
            continue
        d.text((right, cy - 12), r["value"], font=_font(38, True), fill=GOLD if first else TEXT, anchor="rm")
        if r.get("bar") is not None:
            d.rounded_rectangle((right - 180, cy + 20, right, cy + 30), radius=5, fill=TRACK)
            d.rounded_rectangle((right - 180, cy + 20, right - 180 + max(10, 180 * r["bar"]), cy + 30), radius=5,
                                fill=GOLD if first else ACCENT)
            if r.get("note"):
                d.text((right - 200, cy + 25), r["note"], font=_font(20), fill=MUTED, anchor="rm")
        elif r.get("note"):
            d.text((right, cy + 25), r["note"], font=_font(20), fill=MUTED, anchor="rm")
    return _png(img)
