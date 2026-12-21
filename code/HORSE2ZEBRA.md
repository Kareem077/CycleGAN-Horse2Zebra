# CycleGAN on horse2zebra

## Reading the results

Extract the complete ZIP before opening `index.html`. The gallery uses local files in `images`. Select **Horse → zebra** or **Zebra → horse** to browse the two full test splits. **Compare** opens a slider for viewing generated and reconstructed images against the original. The PDF report discusses five selected examples.

The run used the 120 testA horses and 140 testB zebras. Each input appears once. No model was trained or fine-tuned. Each first-pass output went directly into the opposite generator in floating point.

- `metrics.csv` lists each original JPEG and its two output PNGs. The suffixes `fake` and `rec` indicate translation and reconstruction. A denotes horse and B denotes zebra.
- `translation_mae` measures the size of the first change. `cycle_mae` measures reconstruction error. Each is the mean absolute difference from the original over all 196,608 RGB values on a 0–255 scale. For a test split, each image carries equal weight.
- `run.json` records the software versions, device, model hashes and summary statistics.
- `code` contains the inference script, gallery builder, verification script, original generator definition and its license.

## Checking the results

The following commands run from the extracted archive folder. The first verification reads the existing images and requires only NumPy and Pillow. It recomputes all scores and the two regions in Figure 4.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.2.5 Pillow==11.2.1
.\.venv\Scripts\python.exe code\verify_horse2zebra.py .
```

## Repeating inference

The published run used Python 3.11.9, PyTorch 2.5.1 with CUDA 12.1 and an NVIDIA RTX 3050 Laptop GPU. These commands install that PyTorch build for Windows. The script can also use a CPU with a compatible PyTorch installation. Small numerical differences are possible across devices and library versions.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe code\evaluate_horse2zebra.py --from-gallery .
.\.venv\Scripts\python.exe code\verify_horse2zebra.py
.\.venv\Scripts\python.exe code\make_gallery.py
```

The evaluator reads only the original JPEGs listed in the gallery manifest. On the first run it downloads the two generator checkpoints from Berkeley and checks their SHA-256 digests against the files used for this experiment. The new gallery goes to `code/results/horse2zebra_pretrained/test_latest/index.html`. The submitted results remain intact.

In the original repository, the evaluator reads `datasets/horse2zebra/testA` and `testB` by default. From that repository root, run the following with the dependencies already installed.

```powershell
py -3.11 evaluate_horse2zebra.py
py -3.11 verify_horse2zebra.py
py -3.11 make_gallery.py --compact CycleGAN_Examples.html
```

## Sources

- [CycleGAN project and paper](https://junyanz.github.io/CycleGAN/), Zhu, Park, Isola and Efros, ICCV 2017.
- [horse2zebra dataset](https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/horse2zebra.zip) and pretrained [horse2zebra](https://efrosgans.eecs.berkeley.edu/cyclegan/pretrained_models/horse2zebra.pth) and [zebra2horse](https://efrosgans.eecs.berkeley.edu/cyclegan/pretrained_models/zebra2horse.pth) weights.
- [Supplied PyTorch repository](https://github.com/amikey/pytorch-CycleGAN-and-pix2pix/tree/079da5c02fd99ef35d7cad0e20c2924b7c2bcffd). The evaluator uses its ResnetGenerator with nine residual blocks and instance normalization. It removes obsolete instance-normalization buffers before checking all parameters strictly. See `code/LICENSE` for the upstream code license.
