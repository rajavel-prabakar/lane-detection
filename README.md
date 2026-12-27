# Road lane detection with SimpleENet

[Open the notebook](lane-detection-with-e-net.ipynb) · [Sample road image](image.png)

This project treats lane detection as binary segmentation. A compact encoder–decoder estimates which pixels belong to lane markings. The white pixels in the output show the predicted mask.

![Road image beside the predicted lane mask](docs/prediction.png)

## Tech stack

Python 3.12, PyTorch, OpenCV, NumPy, Pillow, scikit-learn and Matplotlib.

## Run the included example

From a terminal with Python 3.12 installed, clone the repository and create an isolated environment.

```sh
git clone https://github.com/rajavel-prabakar/lane-detection.git
cd lane-detection
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run the following from the repository root.

```sh
python -m pip install jupyterlab torch numpy pillow opencv-python matplotlib pandas seaborn scikit-learn tqdm
python -m jupyterlab lane-detection-with-e-net.ipynb
```

The notebook mixes training and inference. For a single prediction, start a fresh kernel and run only these steps in the [notebook](lane-detection-with-e-net.ipynb).

1. In a new cell, run `import torch, torch.nn as nn, torch.nn.functional as F`. Also run `import numpy as np` and `import matplotlib.pyplot as plt`.
2. Run the cell beginning with `class InitialBlock`. It defines the three classes needed to load the checkpoint.
3. Run the device selection and `torch.load` cell, then run the cell defining `display_result_NEW`.
4. Run the final cell using `./image.png`. It should display the input and mask side by side. Change `input_image_path` to try a different image.

Only load a trusted checkpoint. The notebook uses full-model deserialization with `weights_only=False`. Despite the filename `efficientnet_full_model.pth`, the notebook defines the network as `SimpleENet`.

## Training and evaluation

Training needs the external TuSimple training set. Place the annotations at `TUSimple/train_set/label_data_0601.json` with the corresponding frame paths under `TUSimple/train_set/`. The preprocessing step reads the JSON lines and builds image and mask pairs at 256 × 256. Back up the checkpoint before running the save cell, which reuses its filename.

![Test frame, annotated lane mask and model prediction](docs/comparison.png)

Compare the annotated and predicted markings for gaps and stray pixels. The training loop uses a channel-wise maximum on a single output channel, so its printed accuracy is unreliable. For quantitative evaluation, threshold the sigmoid output and measure mask overlap with IoU or Dice.
