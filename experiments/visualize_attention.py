"""Show the first eligible validation image per class with frozen seed-17 gates."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F

from tfbi_hqml.data import BRISCDataset
from tfbi_hqml.research_io import load_selected_model, read_csv


def main():
    root=Path("data/raw/brisc2025/brisc2025")
    manifest=Path("data/splits/brisc_grouped_v3_e02_masks.csv")
    links={r["sample_id"]:r for r in read_csv("data/extensions/attention/validation_mask_links.csv") if r["eligible"]=="True"}
    dataset=BRISCDataset(manifest,root,"validation",load_masks=False)
    selected={}
    for row,image,_ in dataset.records:
        if row["sample_id"] in links and row["class_label"] not in selected:
            selected[row["class_label"]]=(row,image,root/links[row["sample_id"]]["mask_path"])
    dataset.records=[selected[k] for k in ("glioma","meningioma","pituitary")]
    samples=[dataset[i] for i in range(3)]
    images=torch.stack([s["image"] for s in samples])
    maps=[]
    for variant in ("M7","M8"):
        model,_=load_selected_model(Path(f"experiments/runs/resnet50_{variant}_seed17/best.pt"),
                Path("data/manifests/test_selection_record.json"),manifest)
        with torch.inference_mode():
            _,gate,_=model.forward_with_attention(images)
            maps.append(F.interpolate(gate.sigmoid(),(224,224),mode="bilinear",align_corners=False)[:,0].numpy())
        del model
    fig,axes=plt.subplots(3,3,figsize=(8,8.8))
    for i,sample in enumerate(samples):
        gray=sample["image"][0]*.229+.485
        for j in range(3):
            axes[i,j].imshow(gray,cmap="gray",vmin=0,vmax=1)
            if j:
                axes[i,j].imshow(maps[j-1][i],cmap="magma",vmin=0,vmax=1,alpha=.55)
            axes[i,j].contour(sample["mask"][0],levels=[.5],colors=["cyan"],linewidths=.8)
            axes[i,j].axis("off")
        axes[i,0].set_title(dataset.records[i][0]["class_label"],fontsize=10)
    for j,title in enumerate(("Glioma: MRI + publisher contour","M7 attention gate","M8 attention gate")):
        axes[0,j].set_title(title,fontsize=10)
    fig.suptitle("Exploratory validation examples - frozen seed 17",fontsize=12)
    fig.text(.5,.01,"First eligible image per class in manifest order; no performance-based selection.\nCyan: technically screened publisher mask. Heatmap: gate value 0-1.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.97))
    path=Path("data/extensions/figures/attention_examples.png")
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path,dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
