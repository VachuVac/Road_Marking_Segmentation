"""Figures for the seminar work (docs/seminar/figures). Photo figures come from git-ignored outputs/ and stay
out of git; the charts are drawn from the result tables in docs/04_evaluation.md and runs/ortho_kandia."""
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[2]
F = Path(__file__).parent / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
BLUE = "#0065BD"

# 1. phase-1 encoder comparison (val pooled IoU, val-chosen threshold)
p1 = [("SmallUNet, scratch (previous)", 0.5759, "s"), ("nnU-Net 2D, scratch", 0.5822, "s"),
      ("U-Net ConvNeXt-B (DINOv3)", 0.7239, "d"), ("U-Net ConvNeXt-T (DINOv3)", 0.7299, "d"),
      ("LinkNet ResNet34", 0.7491, "i"), ("UPerNet ConvNeXt-B (DINOv3)", 0.7521, "d"),
      ("U-Net ResNet34", 0.7566, "i"), ("DeepLabV3+ ResNet50", 0.7675, "i"),
      ("U-Net HRNet-W18", 0.7740, "i"), ("U-Net++ EfficientNet-B5", 0.7811, "i"),
      ("SegFormer MiT-B2", 0.7876, "i"), ("U-Net ConvNeXt-T (IN-22k)", 0.7883, "i"),
      ("SegFormer MiT-B5", 0.7950, "i"), ("DPT ViT-B/16 (DINOv3)", 0.8100, "d")]
col = {"s": "#9a9a9a", "i": "#7fb2e5", "d": BLUE}
fig, ax = plt.subplots(figsize=(6.3, 3.6))
ax.barh([n for n, _, _ in p1], [v for _, v, _ in p1], color=[col[c] for _, _, c in p1])
for i, (_, v, _) in enumerate(p1):
    ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlim(0.5, 0.92); ax.set_xlabel("validation IoU (pooled)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=col["s"], label="no pretraining"), Patch(color=col["i"], label="ImageNet (supervised)"),
                   Patch(color=col["d"], label="DINOv3 (self-supervised)")], loc="lower right", fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(F / "phase1.pdf"); plt.close(fig)

# 2. photos (git-ignored): one median test image, ortho crops, agreement overview
def save(src, dst, width, top=0):
    im = cv2.imread(str(src))[top:]; s = width / im.shape[1]
    cv2.imwrite(str(F / dst), cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])

t = R / "outputs/test_dpt_vit_l_seed1"
save(next(t.glob("*9TGV-97P5_1_photo.jpg")), "photo_test_example_photo.jpg", 1200, top=66)  # drop the label strip
save(next(t.glob("*9TGV-97P5_2_prediction.jpg")), "photo_test_example_pred.jpg", 1200, top=66)
k = R / "outputs/kandia_ortho_vs_photos"
save(k / "agreement_direct_vs_mosaic.jpg", "photo_ortho_agreement.jpg", 2400)
for n in ["crop_01", "crop_06", "crop_disagree_01", "crop_disagree_02"]:
    im = cv2.imread(str(k / f"{n}.jpg"))
    w = (im.shape[1] - 2 * 8) // 4 * 3 + 2 * 8  # drop the 'average' panel: ortho | direct | mosaic
    cv2.imwrite(str(F / f"photo_{n}.jpg"), cv2.resize(im[:, :w], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
im = cv2.imread(str(k / "crop_disagree_01.jpg"))
cv2.imwrite(str(F / "photo_avg_double.jpg"), cv2.resize(im, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("ok")
