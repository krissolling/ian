"""MCP server for the font library: the tools in tools.py, over stdio.

    uv run --locked ian.py serve

The library (and each glyph's bitmaps, on first use) loads once and stays in
memory, so searches take tens of milliseconds instead of seconds.
"""

import os
from pathlib import Path
from functools import wraps

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

import agent_tools
from catalogue_store import catalogue_fonts
from font_options import font_options
import specimens
import recognition
import recognition_review
import tools

os.environ.setdefault(
    "FONTSIM_GLYPH_CACHE",
    str(Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fontsim"),
)

server = MCPServer(
    "ian",
    instructions=(
        "For discovery start with shortlist. Prefer measured classes over optional label filters. Supply lines for exact copy, change and hold "
        "for requirements, targets for preferences. Use tabular for aligned digits, fit_text "
        "for savings. Check why, notes, rejected counts and relaxation previews. Never present "
        "a near miss as a verified result. Use covers only for broad writing-system coverage. "
        "script refers to handwriting. include_pixel allows pixel designs. Resolve suggested names. "
        "For file versions, non-Latin and unmeasured faces use catalogue_fonts. Pass source_id as "
        "name to font_options for alternates, axis settings, fit and previews. Report the settings. "
        "For visual choice use blind_specimens followed by reveal_specimens. "
        "For screenshots use recognize_font with exact text and a region excluding captions. "
        "Provide second for another real sample. follow_up and historical confidence are experimental. "
        "Use validation_text to preview other copy, width_fit for size and height change, paragraph "
        "and column_width_px for wrapping, paragraph_ranking for known breaks. These do not verify unseen "
        "source glyphs. Use review=true then rank_font_matches for anonymous comparison. "
        "Only recommend returned faces. Distinguish measurements, predictions and visual judgement."
    ),
)


def actionable(fn):
    """Expose expected query failures to the caller without leaking unexpected exceptions."""

    @wraps(fn)
    def call(*args, **kwargs):
        try:
            tools.refresh_if_changed()
            return fn(*args, **kwargs)
        except LookupError as exc:
            if type(exc) is not LookupError:
                raise
            raise ToolError(str(exc)) from exc

    return call


for fn in [
    *tools.TOOLS,
    agent_tools.shortlist,
    agent_tools.fit_text,
    catalogue_fonts,
    font_options,
    specimens.blind_specimens,
    specimens.reveal_specimens,
    recognition.recognize_font,
    recognition_review.rank_font_matches,
]:
    server.tool()(actionable(fn))

if __name__ == "__main__":
    server.run()
