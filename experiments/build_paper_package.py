"""Generate an anonymized IEEEtran draft from the frozen minimum-study results."""

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tfbi_hqml.research_io import digest, write_json


ROOT=Path(__file__).resolve().parents[1]


def main():
    report_path=ROOT/"data/e03/test_comparison.json"
    report=json.loads(report_path.read_text())
    if report["status"]!="ALL_33_TEST_EVALUATIONS_VERIFIED":
        raise ValueError("Frozen study is incomplete")
    output=ROOT/"output/pdf"
    source=ROOT/"docs/submission"
    source.mkdir(parents=True,exist_ok=True)
    output.mkdir(parents=True,exist_ok=True)
    figures=source/"figures"
    figures.mkdir(exist_ok=True)
    for name in ("test_macro_f1_by_arm.png","robustness_comparison.png"):
        shutil.copyfile(ROOT/"data/e03/figures"/name,figures/name)
    # Render at the actual single-column publication size for legible labels.
    plt.rcParams.update({"font.size":8})
    fig,ax=plt.subplots(figsize=(3.5,2.5))
    for x,variant in enumerate(("M7","M8","M8-aug-ce-only")):
        values=[r["macro_f1"] for r in report["evaluations"] if r["stress"]=="clean" and r["variant"]==variant]
        ax.scatter(np.arange(3)*.09+x-.09,values,s=18,color="#264653")
        ax.errorbar(x,np.mean(values),yerr=np.std(values,ddof=1),color="#e76f51",capsize=4,fmt="D",markersize=4)
    ax.set(xticks=range(3),xticklabels=["M7","M8","Control"],ylim=(0,1),ylabel="Internal-test macro-F1")
    ax.scatter([],[],s=18,color="#264653",label="Training seeds")
    ax.errorbar([],[],yerr=[],color="#e76f51",capsize=4,fmt="D",markersize=4,label="Mean and sample SD")
    ax.legend(loc="lower left",frameon=False,fontsize=7)
    ax.grid(axis="y",alpha=.2);fig.tight_layout();fig.savefig(figures/"test_macro_f1_by_arm.png",dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(3.5,3.9))
    settings={"contrast-0.95":"C0.95","contrast-1.05":"C1.05","noise-0.005":"N.005","noise-0.01":"N.01"}
    for y,row in enumerate(report["robustness"]):
        low,high=row["paired_ci95"]
        ax.plot([low,high],[y,y],color="#2a788e",linewidth=1)
        ax.scatter(row["control_drop_minus_m8_drop"],y,s=12,color="#2a788e")
    ax.set(yticks=range(12),yticklabels=[f'{settings[r["stress"]]} / {r["seed"]}' for r in report["robustness"]],
           xlabel="Control drop minus M8 drop")
    ax.axvline(0,color="gray",linestyle="--",linewidth=.8);ax.invert_yaxis()
    fig.tight_layout();fig.savefig(figures/"robustness_comparison.png",dpi=300);plt.close(fig)
    lines=[]
    for result in report["primary_per_seed"]:
        low,high=result["paired_ci95"]
        lines.append(f'{result["seed"]} & {result["M8_minus_M7"]:+.4f} & [{low:+.4f}, {high:+.4f}] \\\\')
    rows="\n".join(lines)
    text=r'''\documentclass[conference]{IEEEtran}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{booktabs}
\usepackage{balance}
\usepackage[hidelinks]{hyperref}
\title{Matched Classical and Simulated Quantum Heads for Tumor-Focused Brain MRI Classification}
\author{\IEEEauthorblockN{Anonymous authors}\IEEEauthorblockA{Research draft for scientific review}}
\begin{document}
\pagestyle{plain}
\maketitle
\begin{abstract}
We evaluated a minimum study of tumor-focused brain MRI classification using a ResNet-50 backbone, a matched classical head (M7), a four-qubit simulated quantum head (M8), and an M8 augmentation-only control. Each arm used three training seeds. The amended BRISC cohort contained 1,803 training, 381 validation, and 383 internal-test images. Training admitted 1,057 technically reviewed same-scan mask links; patient independence remains unverified. All nine validation-selected checkpoints were frozen before test access. The mean paired internal-test macro-F1 difference, M8 minus M7, was DELTA, with sample standard deviation SD across seeds. Four prespecified photometric stressors compared M8 with its control. These results characterize an analytic simulator on a public-image cohort and do not establish clinical validity or quantum advantage.
\end{abstract}
\begin{IEEEkeywords}brain MRI, matched comparison, quantum machine learning, reproducibility, attention\end{IEEEkeywords}
\section{Introduction}
Hybrid quantum classifiers are often compared with classical architectures that differ in representation size, data handling, or supervision. Such comparisons can conflate circuit effects with conventional design choices. We therefore ask whether a four-qubit representation adds predictive value when a classical comparator has the same backbone, attention pathway, representation parameter count, and losses.

The contribution is a traceable matched comparison with explicit scope and negative results. The study uses four dataset categories: glioma, meningioma, pituitary, and no\_tumor. An image label cannot establish pathology, grade, molecular subtype, or a patient diagnosis. We do not claim a new quantum primitive, hardware speedup, or established superiority over unrelated state-of-the-art systems.

\section{Data and Study Design}
\subsection{Audit and development history}
BRISC supplies separately organized classification and segmentation resources~\cite{brisc}. Exact bytes and decoded-pixel checks, perceptual duplicate screening, and classification--segmentation linkage review informed conservative image groups. Original publisher partition labels were not treated as proof of independence. Patient identifiers were unavailable for establishing patient-level separation.

The initial conservative cohort contained 2,307 images. A five-epoch M1 pilot missed all 14 pituitary validation images. A documented training-only amendment added 260 publisher-training pituitary representatives while preserving validation and test membership. The same pilot protocol improved validation macro-F1 from 0.6121 to 0.8160. This amendment preceded the nine-run study.

The final manifest contains 1,803 training, 381 validation, and 383 test images. Training masks comprise 588 glioma, 151 meningioma, and 318 pituitary links. Five disputed annotations were withheld. Only 630 admitted masks survive the base $7\times7$ attention grid. Missing or vanished masks do not become negative masks. Technical automated review delegated by the user does not constitute clinical adjudication.

\subsection{Scope and freezing}
The minimum study includes M7, M8, and the M8 augmentation-only control at seeds 17, 29, and 53. All nine checkpoints selected by validation macro-F1 were frozen with input and checkpoint hashes before test evaluation. The wider 72-cell backbone/ablation design was deferred before test access because of CPU runtime, interruptions, uncertain patient identity, and unfavorable quantum validation differences. Later extensions are explicitly exploratory.

\section{Methods}
\subsection{Shared visual representation}
Images are converted to grayscale, repeated over three channels, resized to fit $224\times224$ while preserving aspect ratio, padded with zero intensity, and normalized using ImageNet statistics. ResNet-50~\cite{resnet} uses TorchVision ImageNet V2 weights. A $1\times1$ convolution and sigmoid produce a spatial attention gate. Global pooling, normalized attention-weighted pooling, and mean attention area are concatenated and projected to four angles, $a=\pi\tanh(Pz)$.

\subsection{Matched heads}
The classical representation is $\tanh(Wa+b+d\odot a)$, with 24 trainable parameters. The quantum representation uses four RY-encoded qubits, two strongly entangling layers with three rotation angles per wire per layer, a CNOT ring, and four Pauli-Z expectations. Its circuit also has 24 trainable parameters. Both representations feed the same four-class linear output. PennyLane~\cite{pennylane} executes analytic expectations on a CPU simulator; no quantum hardware was used.

\subsection{Training objective and control}
M7 and M8 combine classification cross-entropy, verified-mask attention supervision (binary cross-entropy plus soft Dice), protected-view cross-entropy, prediction JS consistency, and four-dimensional feature MSE. Their initial mask, consistency, and feature weights are 0.5, 0.2, and 0.1 respectively; protected-view cross-entropy has weight 0.5. Background perturbations protect the tumor and a 12-pixel margin. Ineligible images contribute classification loss without mask or background terms.

The augmentation-only control retains the quantum head, mask loss, and protected-view cross-entropy, while removing JS and feature consistency. It isolates their combined effect rather than the effects of individual terms.

Training uses AdamW, an effective batch size of 16 from microbatches of four, five frozen-backbone warmup epochs, and subsequent fine-tuning of the terminal ResNet stage. Head and backbone learning rates start at $10^{-3}$ and $10^{-5}$. Training runs for at most 50 epochs with patience seven on validation macro-F1. Atomic recovery checkpoints preserve optimizer, scheduler, and random-generator state.

\subsection{Endpoints and statistical analysis}
The primary endpoint is clean internal-test macro-F1 for M8 minus M7, paired within seed. Each seed uses 2,000 paired leakage-group bootstrap replicates and a 95\% percentile interval, with bootstrap seed 20261105. We report the mean and sample standard deviation of the three paired effects. These intervals describe recorded image groups; they cannot establish patient-level independence or account for every source of model-selection uncertainty.

Four mask-free stress settings were frozen: contrast factors 0.95 and 1.05, and Gaussian noise standard deviations 0.005 and 0.01 on the $[0,1]$ intensity scale. The secondary endpoint is the control's clean-to-stressed macro-F1 drop minus M8's drop. Twelve secondary intervals are descriptive and unadjusted, an explicitly recorded prospective deviation from the wider protocol's adjustment proposal. A sampled technical review used eight training images; it did not establish clinical plausibility.

\section{Results}
\subsection{Primary comparison}
Mean internal-test macro-F1 was 0.8886 for M7, 0.7998 for M8, and 0.8352 for the augmentation-only control. The paired M8-minus-M7 mean was DELTA (sample standard deviation SD). Table~\ref{tab:effect} gives all seed effects. No best-seed selection was performed.
\begin{table}[t]
\caption{Paired internal-test macro-F1 effects. Image-group intervals do not prove patient independence.}
\label{tab:effect}\centering
\begin{tabular}{rrc}\toprule Seed & M8 minus M7 & Paired 95\% interval\\\midrule
ROWS
\bottomrule\end{tabular}
\end{table}
\begin{figure}[t]\centering
\includegraphics[width=\columnwidth]{figures/test_macro_f1_by_arm.png}
\caption{All three seeds for each frozen arm. Variation is retained rather than reduced to the best run.}\label{fig:main}
\end{figure}

\subsection{Robustness and cost}
Secondary differences varied in direction across seeds and perturbations. Individual favorable intervals should not be interpreted as a consistent robustness benefit across the battery. Full per-condition predictions, clipping measurements, and all twelve paired intervals accompany the measured manuscript.
\begin{figure}[t]\centering
\includegraphics[width=\columnwidth]{figures/robustness_comparison.png}
\caption{Prespecified secondary robustness comparisons. C denotes contrast factor; N denotes noise standard deviation, followed by seed. Intervals are exploratory and unadjusted.}\label{fig:robustness}
\end{figure}

The nine accepted histories record 48.33 hours of training on an Intel Core i5-1135G7 CPU with four cores and eight logical processors. This excludes lost partial epochs and an archived first attempt. All arms contain 23,526,517 model parameters. Mean clean evaluation times were 47.56~s (M7), 45.24~s (M8), and 57.85~s (control). These are workflow wall times including loading and metrics in the timed loop. They do not measure quantum speedup. Peak process memory was not reliably recorded.

\section{Discussion and Limitations}
The primary effects favor the matched classical head on this cohort. A simulated circuit need not improve a small representation merely because it is quantum-derived. The matched design supports a narrow head comparison; it cannot isolate each attention, mask, or consistency component independently.

Patient identifiers and clinical adjudication are unavailable. Multiple slices from one patient may remain across recorded groups. Public JPEG categories omit disease grade, molecular information, and clinical context. Meningioma and pituitary held-out sample sizes are limited. The single-backbone minimum study does not validate the wider factorial proposal. Reusing the already inspected internal test in subsequent extensions cannot yield a new untouched confirmatory result.

Held-out attention checks, circuit sensitivity, and external-image screening are separately recorded post-study extensions. They do not retrospectively change the original frozen hypothesis or establish clinical validity. The educational information component is separate from training and does not prescribe treatment.

\section{Conclusion}
This nine-run study found a mean internal-test macro-F1 difference of DELTA for M8 relative to M7. Reporting the negative matched result, all seeds, and explicit provenance limits supports reproducible assessment of this analytic-simulator comparison. Independent patient-level confirmation remains necessary for broader claims.

\balance
\section*{Reproducibility and Declarations}
The study uses Python 3.12, PyTorch 2.10.0 CPU, TorchVision 0.25.0 CPU, and PennyLane 0.45.1. The repository includes frozen manifests, checkpoint hashes, per-image predictions, recovery state, bootstrap settings, and figure generators. Human authors must review scientific accuracy and confirm data licensing and institutional requirements.

This is an anonymized research draft. Author identities, affiliations, contributions, funding, conflicts, institutional determinations, venue selection, and final submission requirements are pending author confirmation. No ethics approval, exemption, or absence of conflicts is asserted. Code and drafting used AI assistance; the applicable venue disclosure requires author review.

\begin{thebibliography}{3}
\bibitem{brisc} A. Fateh et al., ``BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification,'' \emph{Scientific Data}, vol. 13, art. 361, 2026, doi: 10.1038/s41597-026-06753-y.
\bibitem{resnet} K. He, X. Zhang, S. Ren, and J. Sun, ``Deep Residual Learning for Image Recognition,'' in \emph{CVPR}, 2016, pp. 770--778.
\bibitem{pennylane} V. Bergholm et al., ``PennyLane: Automatic differentiation of hybrid quantum-classical computations,'' arXiv:1811.04968.
\end{thebibliography}
\end{document}
'''
    text=text.replace("DELTA",f'{report["primary_mean_delta"]:.4f}').replace("SD",f'{report["primary_delta_sample_sd"]:.4f}').replace("ROWS",rows)
    (source/"paper.tex").write_text(text,encoding="utf-8")
    write_json(source/"build_provenance.json",{"test_report_sha256":digest(report_path),
        "paper_source_sha256":digest(source/"paper.tex"),"author_review":"PENDING",
        "venue_specific_validation":"PENDING_VENUE_SELECTION","clinical_review":"NOT_PERFORMED",
        "format":"IEEEtran conference draft; no conference-specific compliance claimed"})
    print(source/"paper.tex")


if __name__=="__main__":
    main()
