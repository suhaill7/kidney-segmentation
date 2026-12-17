"""Video demo - NO-KIDNEY image. Runs the full pipeline on ONE test slice that has no kidney.

    python demo_no_kidney.py

Test image case_00035_z076: 35 mm above the top of the kidneys (liver and spleen, no kidney).
There is no kidney, but the segmentation still outlines something (here part of the liver), because
the rule filter always keeps the best blob on each side. Phase 3 must then decide from the shape /
texture of that blob that it is NOT a kidney - here the SVM correctly says no.
(The other above-kidney test slice, case_00035_z073, is the one the SVM gets wrong: it calls it a kidney.)
Needs outputs/settings.json and outputs/phase3_svm_models.joblib (made by run_all.py).
"""
import matplotlib.pyplot as plt

from predict import process_image

IMAGE = "dataset/no_kidney/test/images/case_00035_z076.png"

r = process_image(IMAGE)        # Phase 1 bilateral -> Phase 2 LoG segmentation -> Phase 3 SVM

fig, axes = plt.subplots(1, 4, figsize=(17, 5))
panels = [(r["original"], "1. Original CT slice (no kidney)"),
          (r["enhanced"], "2. Phase 1: bilateral filter"),
          (r["mask"], "3. Phase 2: LoG mask (not a kidney)"),
          (r["overlay"], "4. Red = what the segmentation outlined")]
for ax, (img, title) in zip(axes, panels):
    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")
kidney = "yes" if r["prediction"]["has_kidney"] else "no"
fig.suptitle(f"NO-KIDNEY example: {IMAGE.split('/')[-1]}    |    Phase 3 SVM: kidney present = {kidney} "
             f"(ground truth: no)", fontsize=13)
fig.tight_layout()
print(f"Segmented area {int((r['mask'] > 0).sum())} px, SVM has_kidney = {r['prediction']['has_kidney']} (truth 0)")
plt.show()
