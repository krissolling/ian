"""Anonymous, equal-size comparisons for the local MCP agent."""

import base64
from collections import OrderedDict
from io import BytesIO
import secrets
import string

import freetype
import recognition_variants as variants
from catalogue_store import read_source
from mcp.types import CallToolResult, ImageContent, TextContent
from PIL import Image, ImageChops, ImageDraw, ImageFont

from agent_tools import (
    exact,
    open_font,
    shape,
    validate_lines,
    validate_tags,
    Unverified,
)

# Keep only the answer keys for the last few comparisons in this process.
_keys = OrderedDict()


def _line(face, text, features, px, axes=None):
    font = open_font(face)
    if axes:
        font.set_variations(axes)
    run = shape(font, text, features)
    ft = (
        freetype.Face.from_bytes(read_source(face), face["face_index"])
        if face.get("uid")
        else freetype.Face(face["path"], face["face_index"])
    )
    ft.set_pixel_sizes(0, px)
    if axes:
        variants.apply(ft, axes, face["caps"]["axes"])
    scale = px / font.face.upem
    pen = 0
    stamps = []
    for info, pos in zip(run.glyph_infos, run.glyph_positions):
        ft.load_glyph(
            info.codepoint, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING
        )
        glyph = ft.glyph
        b = glyph.bitmap
        if b.width and b.rows:
            if b.pixel_mode != freetype.FT_PIXEL_MODE_GRAY or b.pitch < b.width:
                raise Unverified("unsupported glyph bitmap")
            stamp = Image.frombytes(
                "L", (b.width, b.rows), bytes(b.buffer), "raw", "L", b.pitch
            )
            x = round((pen + pos.x_offset) * scale) + glyph.bitmap_left
            y = -glyph.bitmap_top - round(pos.y_offset * scale)
            stamps.append((x, y, stamp))
        pen += pos.x_advance
    if not stamps:
        raise Unverified("no visible ink")
    return stamps


def _sheet(rows, text, features, px, recipes=None):
    lines = []
    for label, face in rows:
        try:
            setting = (recipes or {}).get(label, {})
            lines.append(
                (
                    label,
                    _line(
                        face,
                        text,
                        setting.get("features", features),
                        px,
                        setting.get("axes"),
                    ),
                )
            )
        except (freetype.FT_Exception, Unverified, OSError) as exc:
            raise LookupError(
                f"Cannot draw {label} without fallback ({exc}). Change the text or candidates."
            ) from exc
    all_ink = [s for _, stamps in lines for s in stamps]
    left = min(0, min(x for x, _, _ in all_ink))
    right = max(x + im.width for x, _, im in all_ink)
    top = min(-px, min(y for _, y, _ in all_ink))
    bottom = max(px // 3, max(y + im.height for _, y, im in all_ink))
    height = bottom - top + 26
    width = max(520, right - left + 108)
    if width > 3000 or height * len(rows) > 2400:
        raise LookupError("Specimen is too large. Use a shorter text or smaller px.")
    page = Image.new("L", (width, height * len(rows)), 255)
    draw = ImageDraw.Draw(page)
    label_font = ImageFont.load_default(size=15)
    for i, (label, stamps) in enumerate(lines):
        base = i * height + 13 - top
        if i:
            draw.line((15, i * height, width - 15, i * height), fill=225)
        draw.text((18, base - px // 2 - 5), label, font=label_font, fill=90)
        for x, y, im in stamps:
            box = (
                84 - left + x,
                base + y,
                84 - left + x + im.width,
                base + y + im.height,
            )
            page.paste(ImageChops.darker(page.crop(box), ImageChops.invert(im)), box)
    data = BytesIO()
    page.save(data, format="PNG")
    return base64.b64encode(data.getvalue()).decode("ascii")


def blind_specimens(
    names: list[str],
    text: str = "Hamburgefonstiv ag 0123",
    anchor: str | None = None,
    px: int = 44,
    features: list[str] | None = None,
) -> CallToolResult:
    """Inspect 2–6 shuffled anonymous candidates with an optional fixed reference.
    Pick a letter before calling reveal_specimens. Use the actual text or glyphs of interest.
    Default instances, same pixel size, no fallback. One shaping run. Returns an image and review ID.
    """
    validate_lines([text])
    validate_tags(features or [])
    if not 2 <= len(names) <= 6 or not 12 <= px <= 96:
        raise LookupError("Supply 2–6 different candidates and px from 12 to 96.")
    faces = [exact(n) for n in names]
    if len({f["id"] for f in faces}) != len(faces):
        raise LookupError("The candidates resolve to duplicate faces.")
    secrets.SystemRandom().shuffle(faces)
    rows = list(zip(string.ascii_uppercase, faces))
    ref = [("Ref", exact(anchor))] if anchor else []
    png = _sheet(ref + rows, text, dict.fromkeys(features or [], True), px)
    token = secrets.token_hex(8)
    _keys[token] = {label: f["name"] for label, f in rows}
    if len(_keys) > 32:
        _keys.popitem(last=False)
    return CallToolResult(
        content=[
            TextContent(
                text=f"Review {token}. Compare the letters before revealing names. {px}px, default instances."
            ),
            ImageContent(data=png, mimeType="image/png"),
        ]
    )


def reveal_specimens(review_id: str, choice: str) -> dict:
    """Reveal a review after recording the preferred letter, or 'none' if no sample fits."""
    mapping = _keys.get(review_id)
    if mapping is None:
        raise LookupError("Unknown or expired review. Generate a fresh blind specimen.")
    label = choice.strip().upper()
    if label not in mapping and label != "NONE":
        raise LookupError("Choose one of the displayed letters or none.")
    return {"choice": mapping.get(label), "faces": mapping}
