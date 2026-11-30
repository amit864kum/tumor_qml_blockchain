# Final-year research demonstration

## Setup and walkthrough

1. **Verify and launch.** Use [the Windows launch commands](final_project_release_guide.md) and open [the local application](http://127.0.0.1:8510/). Show the research-use notice and seed-53 checkpoint line. The ready-made synthetic fixtures are in the release’s `examples` folder. They exercise the interface and have no clinical labels.
2. **Explain the objective.** The project compares lesion-guided classical and hybrid classifiers for four image-level labels. ResNet-50 produces local features, learned attention and global pooling summarize them, and four projected values enter a four-qubit variational circuit. A PennyLane CPU simulator returns four Pauli-Z expectations for the final classifier. The matched classical model replaces the circuit with a classical nonlinear transformation. [Verified architecture](../output/mri_final_working/src/tfbi_hqml/models.py)
3. **Upload one slice.** Use `synthetic-a.jpg` to show a scored example and `synthetic-b.jpg` to show **Uncertain—specialist review required**. Both states were observed in the verified browser run. Point out the four ranked scores, dataset class definitions and checkpoint. A withheld class decision differs from rejecting an invalid input. The cutoff is about 68.9% on the frozen validation-scaled scores. A passing score is neither a diagnosis nor tumor area.
4. **Show rejection and batch isolation.** Upload `synthetic-blank.png`. Show the invalid-input message and absence of scores or class. Then submit `synthetic-a.jpg`, the blank image and `synthetic-b.jpg` together. Show each item’s own result and the isolated blank-file error.
5. **Review a montage.** Select `synthetic-eight-panels.png` in the montage form. Open panel review, inspect the suggested bounds at original pixel resolution and confirm the eight boxes. Edit one box to demonstrate its confirmation resets. Classify the confirmed panels and optionally save an extracted PNG. Submit that exact PNG individually to demonstrate parity. The app reports one result per slice.
6. **Demonstrate education separately.** Select a hypothetical clinician-confirmed diagnosis in the education panel and show that the source appears only after manual attestation. For example, use the glioblastoma record to show an NCI-sourced discussion of temozolomide in context. Show the separate supportive-care section and clear the confirmation to reset the panel. The MRI result never triggers this workflow. Use synthetic scenarios and make clear the checkbox models a user attestation. [NCI source](https://www.cancer.gov/types/brain/hp/adult-brain-treatment-pdq)

## Close with observed results and limits

| Historical slice result | Observed value |
|---|---:|
| BRISC, installed hybrid seed 53 | 348/383 correct, **90.86%** |
| BRISC, mean of three matched seeds | **93.99% classical**, **91.04% hybrid** |
| BRISC, installed hybrid meningioma recall | **18/36**, 50.00% |
| Screened BDNeuro, installed hybrid | **148/221**, 66.97% |
| Screened BDNeuro, accepted but wrong | **56/200** |

Explain the stronger classical comparison, external performance decline, absent verified patient independence, residual accepted errors and lack of personalized prescribing. The prototype demonstrates reproducible slice classification and a separate educational lookup. The demo fixtures and individual successful predictions establish software behavior only. Optional outlines are experimental and quantitative tumor area remains withheld. [Archived results and limits](../docs/comprehensive_independent_research_gap_audit.md) · [Phase 9 feature matrix](final_project_feature_completion.md)
