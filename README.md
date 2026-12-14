# Ian

**Search your font library with a screenshot or in plain language.** Ian is a local [MCP](https://modelcontextprotocol.io/) server that lets your agent match letterforms, check font features and proof real copy.

> What’s the serif on this book jacket? Set the title in my three closest matches. Then show me a heavier cut with less contrast.

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/screenshot-match-mobile.png">
  <img src="docs/figures/screenshot-match.png" alt="Ian matches a crop of “Forma” in Bodoni Moda to GFS Didot, Libre Bodoni and Playfair Display.">
</picture>

Ian ranked these substitutes from 121 faces with Bodoni Moda excluded. A visual match can’t prove identity.

> Find a serif with less contrast than Baskerville, a double-storey `a`, oldstyle figures and an italic. Keep the upright cuts between weights 400 and 500.

## Briefs to give your agent

| Application | Brief |
|---|---|
| Wordmark | “Find regular and medium sans faces with a `G` like this one. Proof ‘GRAIN’ blind so I can check the diagonal cut on the bar.” |
| Editorial | “Proof this headline at both optical-size extremes, at weights 400 and 900 where available. Hold the point size fixed.” |
| Packaging | “Fit this product name into 48 mm at 16 pt. Try the width axis before changing families.” |
| Type design | “Compare two cuts on `nnnonnoo`. Separate changes in ink width from changes in mean sidebearings. Did the counter of `n` narrow too?” |
| Brand rollout | “Check the desktop and web releases for Polish names, small caps and tabular figures on this copy.” |

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/optical-size-mobile.png">
  <img src="docs/figures/optical-size.png" alt="An overlay of the capital R in Source Serif 4 at weight 400. “Rag” measures 1.896 em at optical size 8 and 1.530 em at 60.">
</picture>

At the same point size and weight, switching Source Serif 4 from `opsz=8` to `opsz=60` makes “Rag” **19.3% narrower**.

## From brief to proof

> For a festival in Łódź, Αθήνα and София, find a sans with a double-storey `a`, single-storey `g`, five weights, italics and tabular figures.

Your agent can turn that into a `shortlist` call.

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

In our test, two finalists had equal-width digits by default. The third needed `tnum` enabled for the timetable. Here’s how that setting works in Fira Sans.

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/tabular-figures-mobile.png">
  <img src="docs/figures/tabular-figures.png" alt="Fira Sans with proportional and tabular figures. With tnum enabled, 11:11, 09:45 and 20:00 each measure 2.480 em.">
</picture>

## How Ian measures type

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/serif-foot-mobile.png">
  <img src="docs/figures/serif-foot.png" alt="The left foot of H in Poppins, Arvo, Libre Bodoni and EB Garamond, enlarged to compare foot width, tip thickness and bracketing.">
</picture>

Arvo and Libre Bodoni have similar foot widths relative to the stem. Their serif tips are 88% and 19% of the stem thickness respectively.

[See how Ian measures serifs, storeys, terminals and contrast, and how it estimates style.](docs/measurements.md)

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

Verify the index by calling `catalogue_fonts` with no arguments.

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
