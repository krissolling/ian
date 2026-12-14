# Ian

Ian is a local [MCP](https://modelcontextprotocol.io/) server that lets your agent compare typefaces and proof OpenType features and variable axes on real copy.

> Our navigation shifts when the active label gets heavier. In Roboto Flex, compare weight 600 with grade +100. Which keeps the labels in place? Show me both.

In our Roboto Flex test, `wght=600` widened **Exhibitions** by 5.0%, **Collection** by 4.5% and **Membership** by 4.0%. At `GRAD=100`, all three kept their default advances.

## Briefs to give your agent

| Task | Brief |
|---|---|
| Exhibition graphics | “‘Architecture and Design’ runs 4 pt over a 132 pt measure in Univers 55 Roman at 12 pt. Find three cuts that fit at the same size. Keep the x-height and stem weight close. Proof them blind.” |
| Type design | “Compare these two cuts on `nnnonnoo`. Separate changes in ink width from changes in mean sidebearings. Did the counter of `n` narrow as well?” |
| Wordmark | “Proof ‘agave’ in Graphik with the default and single-storey `a`. Which stylistic set makes the switch? How much does the wordmark widen?” |
| Editorial substitution | “Use these two specimen crops to find a local substitute. Rank the closest faces by how well they preserve the supplied line breaks, then show me where the letterforms differ.” |

## Setup

Install [uv](https://docs.astral.sh/uv/) and index a folder of trusted fonts.

```sh
git clone https://github.com/krissolling/ian.git
cd ian
uv sync --locked
uv run --locked ian.py index "/absolute/path/to/fonts"
uv run --locked ian.py status
```

Add Ian to your MCP client, replace the checkout path and reconnect.

```json
{
  "mcpServers": {
    "ian": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/ian", "run", "--locked", "ian.py", "serve"]
    }
  }
}
```

Ask the agent to call `catalogue_fonts` without arguments to verify the index.

## Two tool calls

**Exhibition graphics · `shortlist`**

Require a 5% reduction in the mean advance of `n` and `o`. Hold the x-height-to-cap-height ratio within 0.03 and stem thickness within 0.01 em of Univers 55 Roman. Verify the title separately against the 11 em measure.

```json
{
  "anchor": "Univers 55 Roman",
  "criteria": {"classes": ["sans"]},
  "change": {"advance_no_em": "less"},
  "min_change_pct": 5,
  "hold": {"xh_ratio": 0.03, "stem_em": 0.01},
  "lines": ["Architecture and Design"],
  "max_em": [11]
}
```

**Navigation · `font_options`**

Repeat with `{"wght": 600}` in place of `{"GRAD": 100}`. Each call measures all three labels against the file defaults and previews the first.

```json
{
  "name": "Roboto Flex",
  "lines": ["Exhibitions", "Collection", "Membership"],
  "axes": {"GRAD": 100},
  "preview": true
}
```

## Tool guide

| Task | Tools |
|---|---|
| Resolve files and versions | `catalogue_fonts`, `find_font_names`, `font_family` |
| Select and refine | `shortlist`, `search_fonts`, `alternatives`, `vocabulary` |
| Inspect and proof | `describe_font`, `compare_fonts`, `fit_text`, `font_options` |
| Review blind | `blind_specimens`, `reveal_specimens` |
| Match screenshots | `recognize_font`, `rank_font_matches` |

## Working limits

- HarfBuzz measures advances. Check overhangs and line breaks in the final layout. Shortlists verify up to 100 ranked candidates.
- The catalogue supports TTF, OTF, TTC, OTC, WOFF and WOFF2. Use a `source_id` to select an exact file and face. Visual measurements depend on Latin reference glyphs. Screenshot matching takes one transcribed line per crop, using Latin A–Z, digits and spaces.
- Indexes live in `.ian/`. Indexing is additive. For replaced files, set `FONTSIM_DB` to a fresh database path for both indexing and the MCP client. Optional classification data and preference weights are excluded.
- Files are read locally. Your MCP client may send paths, copy, crops and specimens to its model provider.

Run the synthetic tests with `uv run --locked python -m unittest discover -s tests`.
