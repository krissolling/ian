# Ian

Ian is a local [MCP](https://modelcontextprotocol.io/) server that lets your agent search your font library by letterform, script coverage and family range, then proof the shortlist on real copy.

> We’re designing a festival identity for Łódź, Αθήνα and София. Find a sans with a double-storey `a` and a single-storey `g`. We need at least five weights for posters, italics for the programme and tabular figures for timetables. Proof the city names and show three options blind.

In one library, three faces passed. Two had equal-width digits by default. The third needed `tnum` enabled in the timetable style.

## Briefs to give your agent

| Application | Brief |
|---|---|
| Identity refresh | “Find a sans close to Univers 55 Roman in the shape of its `R` and x-height, with more open apertures. Proof both wordmarks side by side.” |
| Annual report | “Find a serif with oldstyle figures in running text. Verify that `lnum` changes the figures and that the digits align in the accounts. Show the settings for each use.” |
| Packaging | “Fit the longest product name into 48 mm at 16 pt. Explore the width axis first. If we need another family, keep the stem weight and cap height close.” |
| Wordmark | “Proof ‘agave’ in Graphik with both forms of `a`. Which stylistic set makes the switch? How much does the wordmark widen?” |
| Type design | “Compare two cuts on `nnnonnoo`. Separate changes in ink width from changes in mean sidebearings. Did the counter of `n` narrow too?” |
| Brand rollout | “Compare the desktop and web releases. Which files support the Polish names, small caps and tabular figures? Verify the features on the supplied copy.” |

## From brief to proof

The festival brief starts with `shortlist`.

```json
{
  "criteria": {
    "classes": ["sans", "two_storey_a", "one_storey_g"],
    "covers": ["greek", "cyrillic"],
    "min_weights": 5,
    "has_italics": true
  },
  "lines": ["Programme — Łódź", "Αθήνα", "София", "09:45 – 11:30"],
  "tabular": true,
  "k": 3
}
```

Ian checks the family range and shapes each line in the shortlisted face. Compare candidates with `blind_specimens`, then proof the chosen weights and italics separately.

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

Verify the index with `catalogue_fonts` without arguments.

## Tool guide

| Task | Tools |
|---|---|
| Resolve files and versions | `catalogue_fonts`, `find_font_names`, `font_family` |
| Select and refine | `shortlist`, `search_fonts`, `alternatives`, `vocabulary` |
| Inspect and proof | `describe_font`, `compare_fonts`, `fit_text`, `font_options` |
| Review blind | `blind_specimens`, `reveal_specimens` |
| Match screenshots | `recognize_font`, `rank_font_matches` |

## Working limits

- Ian verifies up to 100 candidates using HarfBuzz advances. Check overhangs and line breaks in layout.
- The catalogue reads TTF, OTF, TTC, OTC, WOFF and WOFF2. Visual measurements require Latin reference glyphs. Screenshot matching accepts one line of Latin A–Z, digits and spaces per crop.
- Indexing adds files to `.ian/`. For replacements, set a fresh `FONTSIM_DB` path for indexing and the client. Optional classification data and weights are excluded.
- Files are read locally. Your MCP client may send paths, copy, crops and specimens to its model provider.

Run the synthetic tests with `uv run --locked python -m unittest discover -s tests`.
