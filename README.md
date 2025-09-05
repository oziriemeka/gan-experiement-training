## CEDAR Signature GAN Experiment

A minimal GAN training experiment on the CEDAR signature dataset. The notebook builds a style-conditioned U-Net generator with AdaIN and a PatchGAN discriminator, performs light EDA, constructs triplet datasets (condition/target/style), and trains with a composite loss (GAN + weighted L1 + SSIM + style-consistency with EMA tracking). Outputs include per-epoch sample grids and checkpoints.

### Contents
- `gan-experiement-training.ipynb`: end-to-end workflow (EDA, dataset pipeline, model, training, backups)
- `requirements.txt`: runtime Python dependencies

### Requirements
- Python 3.9–3.11 recommended
- See `requirements.txt` for packages:
  - TensorFlow (tested with 2.17–2.20)
  - OpenCV, NumPy, Pandas, Matplotlib
  - `kagglehub` for dataset download

Note: On Google Colab/Kaggle, the preinstalled TensorFlow typically satisfies the version range. On macOS Apple Silicon, if pip has trouble installing `tensorflow`, consider installing `tensorflow-macos` manually and removing the `tensorflow` line from `requirements.txt`.

### Quickstart
```bash
# 1) Clone and enter
git clone <your-repo-url>.git
cd <repo-folder>

# 2) (Optional) Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate

# 3) Install dependencies
pip install -r requirements.txt

# 4) Launch Jupyter and open the notebook
pip install notebook  # if you don't already have it
jupyter notebook
```

### Data
This project uses the CEDAR signatures dataset. The notebook shows how to fetch it with `kagglehub`:
```python
import kagglehub
path = kagglehub.dataset_download("shreelakshmigp/cedardataset")
print(path)
```
Adjust the dataset root inside the notebook if needed. In hosted environments (Kaggle/Colab), it may default to paths like `/kaggle/input/cedardataset/signatures`.

- Dataset: [CEDAR Signatures on Kaggle](https://www.kaggle.com/datasets/shreelakshmigp/cedardataset)

### Running the experiment
- Open `gan-experiement-training.ipynb` and run cells top-to-bottom.
- Training artifacts are written under working/output folders referenced in the notebook (e.g., `samples/`, `checkpoints/`, `best_models/`).
- Some cells include Google Drive backup/restore helpers for Colab. They are optional and can be skipped locally.

### Notes
- A GPU is strongly recommended for training speed.
- If you encounter TensorFlow install issues locally, try matching the versions in `requirements.txt`, or run on Kaggle/Colab where the environment is preconfigured.

### Acknowledgements
- CEDAR dataset authors and Kaggle hosters.

### License
Add a license of your choice (e.g., MIT) before publishing publicly.
