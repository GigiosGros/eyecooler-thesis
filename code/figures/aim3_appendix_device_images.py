"""Appendix (Selected photographs), Figure fig:app-device-images: the two device images of the defense deck.

Added 2026-12-09.
  A  animal 4, session 3 (120-min session): infrared image of the head during cooling, whole frame
     (study image 110452-410; the deck, slide 23, shows the same frame)
  B  animal 5, session 2 (60-min session), left eye: RETeval camera frame of the Jet electrode through the
     central opening of the device (export 261030-2 ... LeftEye-0; identical, pixel for pixel, to slide 24)
The originals are copied unchanged to figures/aim3/sources/device_images/ under neutral names (the public
repository carries no supplier order codes or initials); the original paths are kept in the manifest.

Output: figures/aim3/appendix-device-images.png
Run:  python -X utf8 code/figures/aim3_appendix_device_images.py
"""
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from provenance import record
from aim3_invivo_figures import STUDY, THESIS

FIG3 = THESIS / "figures" / "aim3"
SRC = FIG3 / "sources" / "device_images"
OUT = FIG3 / "appendix-device-images.png"
CHOSEN = [
    ("A", "animal4_session3_infrared_head.jpg",
     STUDY / "Pig 4" / "Session 3 - 2hr" / "09 - Thermal Imaging"
     / "Pig4_*-261013_S3-2hr_Thermal_110452-410_*261020.jpg"),   # pattern: no supplier code or initials
    ("B", "animal5_session2_left_eye_jet_camera.png",
     STUDY / "Pig 5" / "Reference" / "Pig 5 ERG Original Files" / "RETeval exports (pupil video, images)"
     / "261030-2_160101_261030081126-LeftEye-0.png"),
]
plt.rcParams["font.family"] = "Arial"


def main():
    SRC.mkdir(parents=True, exist_ok=True)
    srcs, imgs = [], []
    for _, name, p in CHOSEN:
        dst = SRC / name
        src = p if "*" not in p.name else next(p.parent.glob(p.name))
        if not dst.exists():
            shutil.copy2(src, dst)
        assert dst.read_bytes() == src.read_bytes(), f"copy differs from original: {dst}"
        srcs.append(dst)
        imgs.append(np.asarray(Image.open(dst).convert("RGB")))
    # equal panel heights: width ratio = aspect ratio of each image
    ratios = [im.shape[1] / im.shape[0] for im in imgs]
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 6.3 / (sum(ratios) + 0.06)), dpi=400,
                            gridspec_kw={"wspace": 0.04, "width_ratios": ratios})
    for ax, (letter, _, _), img in zip(axs, CHOSEN, imgs):
        ax.imshow(img)
        ax.axis("off")
        ax.text(0.0, 1.01, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
                va="bottom", ha="left")
    fig.savefig(OUT, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    record(__file__, [OUT], srcs, origins={s.name: str(p) for s, (_, _, p) in zip(srcs, CHOSEN)},
           notes="Deck images of slides 23 (infrared, animal 4 S3) and 24 (Jet camera, animal 5 S2); "
                 "added to the appendix 2026-12-09",
           manifest=FIG3 / "MANIFEST.json")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
