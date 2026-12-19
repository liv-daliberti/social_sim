# License scope and third-party material

The repository's MIT license applies to software originally authored for this
project. The data component's CC BY 4.0 license applies to the authors' original
data contributions, including synthetic forecasting materials and derived model
results. The authors are Liv G. d’Aliberti, Lillio Mok, Kate Sieck and Manoel Horta
Ribeiro. See `CITATION.cff` for the accompanying paper.

These licenses do not replace the terms of underlying third-party material:

| Material | Treatment |
| --- | --- |
| Historical Polymarket questions, resolution criteria and market observations | Third-party source material retained in derived task files; original rights and source terms remain applicable. Bulk upstream scrapes are excluded. |
| Model outputs and provider/checkpoint identifiers | Preserved as research records with original provenance; no model weights are redistributed. |
| Publisher/conference LaTeX templates and bibliography styles | Original headers and attributions are retained; the project's MIT grant does not relicense these files. |
| Bundled LaTeX packages, including `wrapfig.sty` | Original notices and license terms remain in their headers. `natbib.sty` is excluded from the release because its header requires a companion source file; use the installed TeX distribution's `natbib` package. |
| Provider logos and icons in manuscript figures | Names, trademarks and artwork remain with their respective owners; no trademark rights are granted. |
| External Python, model-training and serving dependencies | Installed separately under their own licenses; environments and checkpoints are excluded from the release. |

The release preserves original file bytes and notices. Individual human-review
records are withheld; the pooled descriptive summary is provided separately.
