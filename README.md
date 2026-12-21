# Cycle consistency in CycleGAN · Horse ↔ Zebra

How much of a photograph survives a round trip through two image generators? This project evaluates pretrained CycleGAN models on all 260 test images from the horse2zebra dataset. It uses the output of the first generator as the input to the second, keeping full floating-point precision between passes. Neither model was fine-tuned.

| Original | Translated | Reconstructed |
| --- | --- | --- |
| ![Horse in profile](images/n02381460_4530.jpg) | ![Generated zebra](images/n02381460_4530_fake_B.png) | ![Reconstructed horse](images/n02381460_4530_rec_A.png) |
| ![Zebra](images/n02391049_1760.jpg) | ![Generated horse](images/n02391049_1760_fake_A.png) | ![Reconstructed zebra](images/n02391049_1760_rec_B.png) |

## Results

The reconstruction was closer to the original than the first translation in **251 of 260 images**. The table shows mean absolute error (MAE) against the original, averaged over RGB channels and pixels on a scale of 0–255. Lower values indicate a closer pixel match. This metric alone cannot tell whether a generated animal looks convincing.

| Round trip | Images | First pass MAE | Cycle MAE | Closer after the cycle |
| --- | ---: | ---: | ---: | ---: |
| Horse → zebra → horse | 120 | 24.32 | 12.77 | 115/120 |
| Zebra → horse → zebra | 140 | 25.85 | 13.17 | 136/140 |

## Explore the project

- Read the [PDF report](CycleGAN_Report.pdf) or download the [editable Word document](CycleGAN_Report.docx).
- For five examples, download [CycleGAN_Examples.html](CycleGAN_Examples.html) and open it locally in a browser.
- For the full gallery, choose **Code → Download ZIP**, extract the archive and open `index.html`. Keep the `images` directory beside it. Use **Compare** to inspect changes with the slider.
- Inspect [per-image scores](metrics.csv), [run settings and summary statistics](run.json) and the [evaluation code](code/evaluate_horse2zebra.py).

## Verify the saved results

Run these commands in PowerShell from the repository root. Verification uses the supplied images and requires no GPU or model downloads.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.2.5 Pillow==11.2.1
.\.venv\Scripts\python.exe code\verify_horse2zebra.py .
```

## Repeat inference

The original run used PyTorch 2.5.1 with CUDA 12.1. The evaluator also supports CPU inference. Outputs can vary slightly across devices. The first run downloads both generators and checks their SHA-256 digests. It reuses the 260 source photographs included here.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe code\evaluate_horse2zebra.py --from-gallery .
.\.venv\Scripts\python.exe code\verify_horse2zebra.py
.\.venv\Scripts\python.exe code\make_gallery.py
```

The new gallery appears in `code/results/horse2zebra_pretrained/test_latest/index.html`. The original results stay in the repository root.

## Sources and credits

- [CycleGAN paper and project](https://junyanz.github.io/CycleGAN/) by Jun-Yan Zhu, Taesung Park, Phillip Isola and Alexei A. Efros, ICCV 2017.
- Berkeley's [horse2zebra dataset](https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/horse2zebra.zip) and pretrained [horse-to-zebra](https://efrosgans.eecs.berkeley.edu/cyclegan/pretrained_models/horse2zebra.pth) and [zebra-to-horse](https://efrosgans.eecs.berkeley.edu/cyclegan/pretrained_models/zebra2horse.pth) generators.
- The [code directory](code/) includes the [PyTorch implementation at commit 079da5c](https://github.com/amikey/pytorch-CycleGAN-and-pix2pix/tree/079da5c02fd99ef35d7cad0e20c2924b7c2bcffd), a Pillow compatibility change and the evaluation, verification and gallery scripts. See the [upstream license](code/LICENSE).
