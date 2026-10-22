"""Visual cards for screen devices (Echo Show style), rendered with Pillow.

No club crests (they are trademarks): each team gets a coloured badge with its
initials. Cards are 1280x720 PNGs returned as MCP image content.
"""

from __future__ import annotations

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
FONTS = Path(__file__).resolve().parent / "assets"


@lru_cache(maxsize=32)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / ("Inter-Bold.ttf" if bold else "Inter-Regular.ttf")), size)


def _hex(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def _badge(d: ImageDraw.ImageDraw, cx: int, cy: int, r: int, short: str, color: str) -> None:
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=_hex(color), outline=TEXT, width=4)
    d.text((cx, cy), short, font=_font(int(r * 0.62), True), fill=TEXT, anchor="mm")


def _fit(d: ImageDraw.ImageDraw, text: str, font, width: int) -> str:
    if d.textlength(text, font=font) <= width:
        return text
    while text and d.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def _png(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def match_card(insight: dict, teams: dict, household_note: str = "") -> bytes:
    """Teams, status/score, market fair probabilities as bars, model xG and likely scores."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    home, away = insight["match"].split(" vs ")
    d.text((48, 48), f"{insight['league']}  ·  {insight['kickoff']}", font=_font(30), fill=MUTED, anchor="ls")
    status = insight["status"].upper() if insight["status"] != "finished" else "FULL TIME"
    sw = d.textlength(status, font=_font(26, True)) + 40
    d.rounded_rectangle((W - 48 - sw, 18, W - 48, 62), radius=22, fill=ACCENT if status != "FULL TIME" else GOOD)
    d.text((W - 48 - sw / 2, 40), status, font=_font(26, True), fill=BG, anchor="mm")

    for cx, name in ((280, home), (W - 280, away)):
        _badge(d, cx, 170, 82, teams[name]["short"], teams[name]["color"])
        d.text((cx, 292), _fit(d, name, _font(38, True), 440), font=_font(38, True), fill=TEXT, anchor="mm")
    centre = insight.get("score", "vs").replace("-", " - ")
    d.text((W / 2, 170), centre, font=_font(84 if "score" in insight else 56, True), fill=TEXT, anchor="mm")

    # Market fair probabilities
    f = insight["market_fair_probability"]
    d.rounded_rectangle((48, 340, W - 48, 520), radius=24, fill=PANEL)
    d.text((80, 382), "Fair chances (market, no bookmaker margin)", font=_font(28, True), fill=TEXT, anchor="ls")
    cols = (("Home", f["home"]), ("Draw", f["draw"]), ("Away", f["away"]))
    cw = (W - 160 - 2 * 40) / 3
    for i, (label, p) in enumerate(cols):
        x = 80 + i * (cw + 40)
        d.text((x, 440), label, font=_font(26), fill=MUTED, anchor="ls")
        d.text((x + cw, 440), f"{p * 100:.0f}%", font=_font(34, True), fill=TEXT, anchor="rs")
        d.rounded_rectangle((x, 462, x + cw, 482), radius=10, fill=TRACK)
        d.rounded_rectangle((x, 462, x + max(20, cw * p), 482), radius=10, fill=ACCENT)

    m = insight["model"]
    d.rounded_rectangle((48, 548, W - 48, 690), radius=24, fill=PANEL)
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


def scoreboard_card(board: list[dict], title: str = "Family prediction league") -> bytes:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((48, 70), title, font=_font(44, True), fill=TEXT, anchor="ls")
    d.text((48, 112), "Right picks vs. what the market expected — who really beats the odds?",
           font=_font(26), fill=MUTED, anchor="ls")
    heads = (("Member", 80, "ls"), ("Right", 560, "rs"), ("Market expected", 860, "rs"), ("Beat market by", 1200, "rs"))
    for text, x, anchor in heads:
        d.text((x, 180), text, font=_font(24, True), fill=MUTED, anchor=anchor)
    if not board:
        d.text((W / 2, 400), "No predictions yet", font=_font(40, True), fill=MUTED, anchor="mm")
    for i, b in enumerate(board[:6]):
        y = 220 + i * 78
        d.rounded_rectangle((48, y, W - 48, y + 64), radius=18, fill=PANEL)
        cy = y + 32
        medal = f"{i + 1}."
        d.text((80, cy), f"{medal}  {b['member']}", font=_font(32, True), fill=TEXT, anchor="lm")
        d.text((560, cy), f"{b['correct']}/{b['settled']}", font=_font(32, True), fill=TEXT, anchor="rm")
        d.text((860, cy), f"{b['expected_by_market']:.1f}", font=_font(30), fill=MUTED, anchor="rm")
        edge = b["picks_above_market_expectation"]
        d.text((1200, cy), f"{edge:+.1f}", font=_font(34, True), fill=GOOD if edge >= 0 else BAD, anchor="rm")
    return _png(img)
