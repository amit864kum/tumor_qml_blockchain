# 08 — References and IEEE citation workflow

The bibliography contains 27 indexed entries. The mapping below covers the current Markdown manuscript. Check final bibliographic metadata and venue formatting before submission.

## Contents
- `references.bib`: 27 bibliographic entries organized by research theme.
- `08_Citation_Index.csv`: key/topic/title/DOI/URL list, for screening which works are actually cited.
- `08_REFERENCES_README.md`: usage and cautions.

## In Overleaf / LaTeX

After recovering or preparing the LaTeX manuscript, place `references.bib` next to `paper.tex` and use:

```latex
A leakage-aware quantum benchmark reports that methodological differences
matter \cite{Duong2026LeakageAwareQML}.

\bibliographystyle{IEEEtran}
\bibliography{references}
```

**Important:** The printed citation numbers are assigned by the final manuscript and IEEEtran, not fixed by the order of entries here. An entry is *not* automatically included in the bibliography unless cited (unless `\nocite{*}` is used, which is generally inappropriate for the final paper).

## Top priority citations
- `Duong2026LeakageAwareQML`: closest negative controlled quantum result and leakage audit.
- `Fateh2026BRISC`: primary image/segmentation dataset paper.
- `Hira2026BDNeuroMRI`: conditional external dataset version, provenance to verify.
- `Srivastava2026QuantumKernel`, `Soliman2026HybridBrainMRI`, `Liu2026DAREFUSE`: close methods to distinguish N1 from.
- `He2016ResNet`, `Tan2019EfficientNet`, `Sandler2018MobileNetV2`: the three CNN architectures.
- `Weller2021EANOglioma`, `Goldbrunner2021EANOmeningioma`, `Fleseriu2025PituitaryConsensus`: broad clinical context, **not** image-derived prescription rules.

## Critical scope limitations
1. **No dataset audit has been executed on the actual BRISC images.** Do not cite any of the references as evidence that our own splits are leakage-free.
2. **No models have been trained.** Do not write numerical superiority, quantum advantage, or clinical-performance claims.
3. **BRISC segmentation and classification records need explicit scan-level linkage checks.** Citation to the dataset paper does not prove a mask matches each classification image.
4. **External validation is conditional.** BDNeuro-MRI is not automatically source-disjoint from every public dataset.
5. **Clinical sources are educational background only.** They are not patient-specific drug recommendation labels; check current guideline versions when curating the information module.
6. Some longer author lists use the standard BibTeX `and others` convention. If the target conference requires all authors, replace with verified complete names before final submission.
7. Software/documentation and datasets are marked as `@misc` because they are **not peer-reviewed research papers**. Verify terms of use and access/version dates at submission.
8. The prior manuscript draft has a numbered bibliography; its bracket numbers are not reusable as BibTeX keys. Replace manual numbering with `\cite{key}` as the manuscript is converted to LaTeX.

## Document 06 citation map

Use this map when converting the [IEEE draft](06_Final_IEEE_Conference_Research_Paper.md). The other research documents use their own numbering.

| Draft reference | BibTeX key |
|---|---|
| [1] | `Fateh2026BRISC` |
| [2] | `Nickparvar2026BrainTumorMRI` |
| [3] | `Hira2026BDNeuroMRI` |
| [4] | `Duong2026LeakageAwareQML` |
| [5] | `Liu2026DAREFUSE` |
| [6] | `Srivastava2026QuantumKernel` |
| [7] | `He2016ResNet` |
| [8] | `Tan2019EfficientNet` |
| [9] | `Sandler2018MobileNetV2` |
| [10] | `Schuld2019FeatureHilbertSpaces` |
| [11] | `Soliman2026HybridBrainMRI` |
| [12] | `Zhou2021MixStyle` |
| [13] | `Guo2017Calibration` |
| [14] | `Geifman2017Selective` |
| [15] | `Tejani2024CLAIM` |
| [16] | `IEEEConferenceTemplates` |
| [17] | `PennyLaneTorchLayerDocs` |
| [18] | `Weller2021EANOglioma` |
| [19] | `Goldbrunner2021EANOmeningioma` |
| [20] | `Fleseriu2025PituitaryConsensus` |
| [21] | `Bergholm2018PennyLane` |

Reference [17] combines two software pages. The existing key covers TorchLayer. If the manuscript still cites StronglyEntanglingLayers separately, add its own version-specific entry. References unique to the other research documents may require additional keys.

## Cross-file consistency
This bibliography is intended for Document 06 (IEEE draft) and Document 02 (literature review). Existing prose may cite additional papers. Apply the map during conversion, verify any new or revised sources, and generate the IEEE bibliography from the cited keys.

## Recommended publication-scope check
Recheck all closely related 2026–2027 publications at submission. This library is **not** a claim that a systematic or exhaustive literature search has been completed. Study claims and novelty must still be validated against primary papers.
