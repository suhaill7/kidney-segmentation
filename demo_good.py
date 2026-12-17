"""Video demo - GOOD result. Runs the full pipeline on ONE test image and shows each step.

    python demo_good.py

Test image case_00003_z086 (never used for tuning). Expected: Dice about 0.95, both kidneys found.
Needs outputs/settings.json and outputs/phase3_svm_models.joblib (made by run_all.py).
"""
import matplotlib.pyplot as plt

from predict import process_image

IMAGE = "dataset/test/images/case_00003_z086.png"

r = process_image(IMAGE)        # Phase 1 bilateral -> Phase 2 LoG segmentation -> Phase 3 SVM

fig, axes = plt.subplots(1, 4, figsize=(17, 5))
panels = [(r["original"], "1. Original CT slice"),
          (r["enhanced"], "2. Phase 1: bilateral filter"),
          (r["mask"], "3. Phase 2: LoG kidney mask"),
          (r["overlay"], f"4. Red = ours, green = ground truth\nDice {r['dice']:.3f}   IoU {r['iou']:.3f}")]
for ax, (img, title) in zip(axes, panels):
    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")
kidney = "yes" if r["prediction"]["has_kidney"] else "no"
fig.suptitle(f"GOOD example: {IMAGE.split('/')[-1]}    |    Phase 3 SVM: kidney present = {kidney} (ground truth: yes)",
             fontsize=13)
fig.tight_layout()
print(f"Dice {r['dice']:.3f}, IoU {r['iou']:.3f}, SVM has_kidney = {r['prediction']['has_kidney']}")
plt.show()
