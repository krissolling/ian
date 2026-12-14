# How Ian reads a typeface

Ian measures the outlines in a font file. A **structural class** applies a rule to those measurements. A **style label** such as humanist or geometric may come from a catalogue or an optional model. You can inspect the evidence for either with `describe_font`.

## 04 · Serif construction

<picture>
  <source media="(max-width: 600px)" srcset="figures/serif-foot-mobile.png">
  <img src="figures/serif-foot.png" alt="The feet of the H in Poppins, Arvo, Libre Bodoni and EB Garamond measure 1.00, 2.51, 2.64 and 3.56 times their stem widths.">
</picture>

Arvo and Libre Bodoni have almost the same foot width relative to the stem. Look at the **thickness of the tip**. In Arvo it’s 88% of the stem. In Libre Bodoni it’s 19%. That difference separates a slab from a hairline serif here.

Ian measures the left stem of `H` at 30% of cap height and finds the widest part of its foot in the bottom 8%. The insets show the feet at a common stem width. A foot wider than about 1.15 times the stem passes the serif test.

| Filter | Additional rule |
|---|---|
| `slab` | Tip at least 40% of the stem, bracketing at most 25% |
| `hairline_serif` | Tip below 20% of the stem, bracketing at most 25% |
| `bracketed_serif` | Bracketing at least 50% |

Bracketing estimates how much of the serif’s height is taken up by the transition into the stem. The test describes one detail of the design. A family with a sturdy foot can pass the slab rule even if a designer would classify it differently.

## 05 · Single- and double-storey a

<picture>
  <source media="(max-width: 600px)" srcset="figures/storeys-mobile.png">
  <img src="figures/storeys.png" alt="Three vertical scans cross two bands of ink in Poppins and three in Source Serif 4.">
</picture>

Trace the dashed lines down each letter. Ian samples at 35%, 42% and 50% of the ink width. If any scan crosses three or more separate stretches of ink, the glyph passes `two_storey_a`. The extra stroke belongs to the hook above the bowl.

## 06 · The open loop of g

<picture>
  <source media="(max-width: 600px)" srcset="figures/counters-mobile.png">
  <img src="figures/counters.png" alt="Poppins and Fira Sans both have one enclosed counter. Fira Sans has four ink runs on the centre scan, revealing its open lower loop.">
</picture>

Counting enclosed spaces alone would put Poppins and Fira Sans together. Ian first checks for two counters. If it finds fewer, it scans at 40%, 50% and 60% of the width. Four or more ink runs on any scan also qualify as `two_storey_g`.

These rules describe the default drawings. To look for another form in the same font, use `font_options` with the letter, the desired number of storeys and a word containing that letter.

## 07 · Terminal angle

<picture>
  <source media="(max-width: 600px)" srcset="figures/terminals-mobile.png">
  <img src="figures/terminals.png" alt="Upper terminal cuts of lowercase c in Poppins at 0°, Fira Sans at 52.8° and Jost at 90°.">
</picture>

Ian looks for a straight cut near the upper-right edge of `c` and `C`. Angles below 15° count as horizontal, 15° to under 70° as angled, and 70° or more as vertical.

The figure shows the lowercase measurement. **The current filter averages the available cuts.** In Source Serif 4 Ian measures 38.4° on `c` and 88.4° on `C`. The average hides the vertical capital cut. For an all-caps wordmark, inspect the capital itself.

## 08 · Stroke contrast and stress

<picture>
  <source media="(max-width: 600px)" srcset="figures/contrast-mobile.png">
  <img src="figures/contrast.png" alt="The thick-to-thin ratios for lowercase o are 1.08 in Jost, 3.00 in EB Garamond and 4.31 in Libre Bodoni. EB Garamond’s stress axis tilts 13.3 degrees.">
</picture>

The fine lines sample thickness perpendicular to the outline. The blue segments mark the weighted 5th and 95th percentiles. Dividing the thicker by the thinner gives the ratio shown. Ian stores its base-two logarithm as `contrast`.

The dashed axis shows **stress**, estimated from how the thickness varies around the bowl. EB Garamond and Libre Bodoni differ in both contrast and stress. A nearly monoline face can give a precise-looking angle even when the modulation is barely visible.

## 09 · From measurements to style

<picture>
  <source media="(max-width: 600px)" srcset="figures/style-estimates-mobile.png">
  <img src="figures/style-estimates.png" alt="The same eleven glyphs are compared across Poppins, Fira Sans and IBM Plex Sans. The experimental model suggests geometric, humanist and neo-grotesque respectively.">
</picture>

You can measure the width of a stem. Calling a design **humanist** takes a different kind of evidence.

The optional [classifier](../classify.py) combines 40 outline measurements with images of `agRQe3&ykGM`. Each glyph is scaled into a 48 × 48 square, preserving its aspect ratio. The model reduces each image to 16 numbers that capture how the drawings vary across fonts. It learns from families with supplied labels.

In a five-fold test on 1,166 families, the first style suggestion agreed with the catalogue label **53%** of the time using measurements alone and **58%** with the glyph images included. The first two suggestions included the catalogue label **76%** of the time. The three examples above are predictions made while those families were held out.

For a brief, start with measurable requirements such as `two_storey_a`. Treat broader style suggestions as candidates for a visual proof. A fresh index supports the structural rules without training data. Style predictions require local labels and training.

[Back to Ian](../README.md)
