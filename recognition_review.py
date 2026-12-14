"""An anonymous page for the vision agent. No external API or retained screenshots."""

from collections import OrderedDict
import base64
from io import BytesIO
import json
import secrets
import string
from typing import Literal

from PIL import Image, ImageChops, ImageDraw, ImageFont
import freetype
from mcp.types import CallToolResult, ImageContent, TextContent

import specimens
from agent_tools import Unverified

_reviews = OrderedDict()


def render(face, text, config, height=112):
    """Natural spacing, common ink height, with the proposed settings fully applied."""
    features = config.get("features", [])
    if isinstance(features, list):
        features = dict.fromkeys(features, True)
    px = min(480, max(148, height * 2))
    stamps = specimens._line(face, text, features, px, config.get("axes"))
    left = min(x for x, y, s in stamps)
    top = min(y for x, y, s in stamps)
    right = max(x + s.width for x, y, s in stamps)
    bottom = max(y + s.height for x, y, s in stamps)
    if (right - left) * (bottom - top) > 24000000:
        raise LookupError("Use a shorter line for visual review.")
    im = Image.new("L", (right - left, bottom - top), 255)
    for x, y, s in stamps:
        box = (x - left, y - top, x - left + s.width, y - top + s.height)
        im.paste(ImageChops.darker(im.crop(box), ImageChops.invert(s)), box)
    return im


def sheet(reference, choices, labels, height=105):
    """Keep relative widths when scaling the source and all alternatives."""
    imgs = [reference, *choices]
    aspect = max(im.width / im.height for im in imgs)
    h = min(height, int(1450 / aspect))
    if h < 14:
        raise LookupError("Use a shorter word for visual review.")
    page = Image.new("L", (round(aspect * h) + 100, len(imgs) * (h + 28)), 255)
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=17)
    for j, (lab, im) in enumerate(zip(["Ref", *labels], imgs, strict=True)):
        y = j * (h + 28)
        if j:
            draw.line((0, y, page.width, y), fill=196 if j == 1 else 231)
        draw.text((12, y + h // 2 + 4), lab, font=font, fill=52)
        page.paste(
            im.resize(
                (max(1, round(h * im.width / im.height)), h), Image.Resampling.LANCZOS
            ),
            (68, y + 14),
        )
    return page


def start(report, candidates, references):
    order = list(range(len(candidates)))
    secrets.SystemRandom().shuffle(order)
    mapping = dict(zip(string.ascii_uppercase, order))
    parts = []
    for item, reference in zip([report, report.get("second")], references):
        try:
            choices = [
                render(candidates[j]["face"], item["text"], candidates[j])
                for j in order
            ]
        except (OSError, ValueError, freetype.FT_Exception, Unverified) as exc:
            raise LookupError(
                "A candidate could not be drawn. Retry without visual review."
            ) from exc
        page = sheet(reference, choices, list(mapping))
        buf = BytesIO()
        page.save(buf, format="PNG")
        parts.append(
            ImageContent(
                data=base64.b64encode(buf.getvalue()).decode(), mimeType="image/png"
            )
        )
    extra = None
    if report.get("validation_mode") == "supplied":
        extra = report["results"][0]["validation"]["word"]
        rows = [(label, candidates[j]["face"]) for label, j in mapping.items()]
        recipes = {label: candidates[j] for label, j in mapping.items()}
        try:
            png = specimens._sheet(
                rows,
                extra,
                {},
                min(70, max(14, round(1950 / len(extra)))),
                recipes=recipes,
            )
        except (
            Unverified,
            OSError,
            ValueError,
            freetype.FT_Exception,
            LookupError,
        ) as exc:
            raise LookupError(
                "Cannot preview this additional copy. Use a shorter validation_text."
            ) from exc
        parts.append(ImageContent(data=png, mimeType="image/png"))
    token = secrets.token_hex(8)
    _reviews[token] = (report, mapping)
    if len(_reviews) > 24:
        _reviews.popitem(last=False)
    task = dict(
        review_id=token,
        labels=list(mapping),
        instruction="Compare with Ref at equal ink height. Inspect corner cuts, stroke ends, counters, width and spacing. Call rank_font_matches with your preferred labels in order and an honest assessment. Choose none when no drawing is useful.",
    )
    if report.get("follow_up"):
        task["follow_up"] = report["follow_up"]
    if "paragraph" in report["results"][0]:
        task["paragraph_fit"] = {
            label: {
                key: value
                for key, value in report["results"][j]["paragraph"].items()
                if key in ("status", "breaks", "overflow", "ink_per_em", "gap_sd_em")
            }
            for label, j in mapping.items()
        }
        task["instruction"] += (
            " Check the anonymous paragraph metrics for overflow and changed line breaks before recommending a substitute."
        )
    if extra:
        task["validation_text"] = extra
        task["instruction"] += (
            " The last sheet shows additional candidate text without a source. Use it to check consistency only."
        )
    return CallToolResult(content=[TextContent(text=json.dumps(task)), *parts])


def rank_font_matches(
    review_id: str,
    order: list[str],
    assessment: Literal["close", "direction", "none"],
    reason: str,
) -> dict:
    """Finish an anonymous screenshot review. Give the best candidates in visual order,
    a grade for your first choice, and the visible evidence. Use an empty order for none.
    Remaining candidates retain their engine order. Similarity scores stay unchanged."""
    if review_id not in _reviews:
        raise LookupError(
            "Unknown or expired review. Run recognize_font with review=true again."
        )
    report, mapping = _reviews[review_id]
    order = [s.strip().upper() for s in order]
    if (
        len(set(order)) != len(order)
        or any(s not in mapping for s in order)
        or not reason.strip()
    ):
        raise LookupError("Give distinct labels from this review and a reason.")
    if bool(order) == (assessment == "none"):
        raise LookupError(
            "Supply at least one label, or an empty order with assessment none."
        )
    chosen = [mapping[s] for s in order]
    by_rank = {i: s for s, i in mapping.items()}
    indices = chosen + [i for i in range(len(mapping)) if i not in chosen]
    rows = [
        dict(report["results"][i], label=by_rank[i], engine_rank=i + 1) for i in indices
    ]
    return {
        **report,
        "status": "reviewed",
        "engine_status": report["status"],
        "assessment": assessment,
        "reason": reason,
        "recommended": order,
        "results": rows,
    }
