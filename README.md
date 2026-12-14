# Ian

Ian is a local [Model Context Protocol](https://modelcontextprotocol.io/) server for working with fonts. It gives a design agent access to the typefaces you already have and checks its recommendations against the actual files.

> I need a sans with a single-storey a. It has to fit “Birmingham International” in 11 em. Show me three options without telling me their names.

Ian can search your library, shape the words with HarfBuzz, reject candidates that exceed the limit and render an anonymous comparison. A vision-capable agent can choose by eye before revealing the names. You can also ask whether a different setting of the **same typeface** solves the problem.

## Get started

You need [uv](https://docs.astral.sh/uv/) and a folder of trusted font files. The checkout pins Python 3.12. Run these commands from the checkout, replacing the example folder with your own.

```sh
git clone https://github.com/krissolling/ian.git
cd ian
uv sync --locked
uv run --locked ian.py index "/absolute/path/to/fonts"
uv run --locked ian.py status
```

The indexer visits subfolders. You can pass several directories at once. It creates a visual index and a file catalogue under `.ian/`. The status command prints the number of source faces and how many have visual measurements. Fonts and databases are supplied locally.

### Connect your agent

Add this entry to your MCP client's configuration. Replace the directory with the **absolute path to the checkout**, and use the full path to `uv` if the client cannot find it.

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

Restart or reconnect your client. Ask the agent to call `catalogue_fonts` without arguments. The counts should match `ian.py status`. The server communicates over stdio and stays warm between calls. Running the serve command in a terminal by itself will wait for an MCP client.

## Things to try

| Ask your agent | What Ian checks |
|---|---|
| “Which of my fonts can set both Αθήνα and Москва?” | Character coverage and actual shaping on separate lines |
| “Can I change the a in this font without switching families?” | OpenType substitutions, outline construction and the supplied word |
| “Make this weight heavier without moving my table columns.” | Sampled weight settings and line advances |
| “Find a similar face that saves 6% on every station name.” | Each line separately at the same point size |
| “Which local fonts look like this screenshot?” | The lettering inside a crop and its candidate settings |
| “Show the finalists anonymously.” | Equal-size specimens with shuffled labels |

### Find fonts that fit

Start with `shortlist`. For the opening example, the tool arguments would be

```json
{
  "criteria": {"classes": ["sans", "one_storey_a"]},
  "lines": ["Birmingham International"],
  "max_em": [11],
  "k": 3
}
```

Use `criteria.targets` for preferences. Use `change`, `hold`, `max_em` and `require_effect` for requirements. Supply one line per writing system and direction. Use `covers` for broad coverage of a character set. The `script` field refers to handwriting style.

Each result includes a reason. An empty or partial shortlist reflects the checked pool, which is capped at 100 ranked candidates. A width near miss is a rejected example. If a font is missing, inspect its versions with `catalogue_fonts` before concluding you do not have it.

### Change one face

Use the exact face name from a search or pass a catalogue `source_id` as `name` to `font_options`. The ID selects a specific file and collection member, even when multiple releases have the same name.

```json
{
  "name": "<source_id>",
  "lines": ["Hamburg", "banana"],
  "letter": "a",
  "storeys": 1,
  "preview": true
}
```

For variable fonts, set `axes` to exact coordinates or use `search_axis` to sample one axis. For instance, combine `"search_axis": "wght"` with `"max_drift_pct": 0` to check for heavier settings that preserve every supplied line's total advance. A preview shows the first line at equal size. Widths are advances in em. Equal advances do not guarantee identical ink bounds, tracking or paragraph breaks.

### Compare a screenshot

Give `recognize_font` a local image path, a transcription and a rectangle in original pixels. The calling agent reads the text and selects the crop. Exclude captions, logos and controls. Leave a small margin around the letters.

```json
{
  "image_path": "/absolute/path/to/specimen.png",
  "text": "Studio",
  "region": [20, 30, 620, 190],
  "review": true
}
```

The matcher supports a single horizontal line of Latin A–Z, a–z, digits and spaces per input. It builds disposable caches on first use. A second crop of the same face can supply new letters. Letter suggestions are experimental. Use `rank_font_matches` in the same session to finish a blind review. A visual match cannot prove a font's identity.

## Tool guide

| Task | Tools |
|---|---|
| Inspect files and resolve names | `catalogue_fonts`, `find_font_names`, `font_family` |
| Discover and refine | `shortlist`, `search_fonts`, `alternatives`, `vocabulary` |
| Inspect differences | `describe_font`, `compare_fonts` |
| Verify copy and settings | `fit_text`, `font_options` |
| Review anonymous specimens | `blind_specimens`, `reveal_specimens` |
| Review screenshots | `recognize_font`, `rank_font_matches` |

## Local data and limits

- **File catalogue.** TTF, OTF, TTC, OTC, WOFF and WOFF2 are supported. The catalogue tracks versions by content digest and face index. Web font data is decoded in memory. Some legacy formats are recorded as unsupported.
- **Visual index.** Similarity is based on measured desktop faces. Measurement depends on Latin reference glyphs. A file without those glyphs may still be found by name or verified against actual text through the catalogue. Default discovery excludes flagged trials and pixel designs. Both have explicit opt-ins.
- **Optional labels.** A fresh index supports measured classes and proportions. Construction, mood and handwriting predictions require local labels and the optional classifier. Reference levels fall back to your library. Additional datasets, category templates, preference weights and confidence calibration are not distributed. Leave experimental preference ranking off.
- **Updates.** Rerun `ian.py index` for additional folders. Visual indexing is additive and skips previously indexed paths. For replacements or removals, create a fresh database by setting `FONTSIM_DB` to a new absolute path and indexing all folders. Give your MCP client the same environment setting. Keep the previous database until you have checked the new one.
- **Privacy.** The server reads files locally. Results can include paths, font names, text, image crops and rendered samples. Your MCP client may forward those to a model provider. Use trusted clients and files. Keep credentials, local configuration, fonts, screenshots, caches and databases out of Git. The software does not determine whether you have permission to redistribute a font.

## Development

```sh
uv run --locked python -m unittest discover -s tests
```

Tests generate their own data, including a small font, a collection and a compressed web font. The stdio test indexes a temporary folder, launches the server and checks an actual MCP preview. No personal font library or model API key is required.
