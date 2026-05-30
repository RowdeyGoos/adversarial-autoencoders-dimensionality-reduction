# Adversarial Autoencoders (Dimensionality Reduction)

![Dimensionality reduction AAE embedding](assets/dimensionality_reduction.png)

*Makhzani, A., Shlens, J., Jaitly, N., Goodfellow, I., & Frey, B. (2016). Adversarial Autoencoders. arXiv preprint arXiv:1511.05644.* [https://arxiv.org/abs/1511.05644](https://arxiv.org/abs/1511.05644)

---

A PyTorch implementation of the **dimensionality reduction** part of the Adversarial Autoencoder paper, with experiments on MNIST.

This part uses an AAE to learn a compact latent representation that can be visualized and evaluated as a clustering or dimensionality-reduction method. The model builds on the semi-supervised AAE setup and changes the latent reconstruction path so that:

- the categorical latent variable selects a learned cluster head,
- the continuous style latent variable captures local variation around that head,
- the decoder reconstructs from the combined low-dimensional embedding,
- a cluster-head penalty encourages the learned heads to remain separated.

## Documents

The repository includes the following code and documents:

- The full implementation can be found here: **[dimensionality_reduction.py](dimensionality_reduction.py)**
- A Jupyter notebook with the MNIST experiment setup, training call, evaluation, and visualization code: **[dimensionality_reduction_experiment.ipynb](dimensionality_reduction_experiment.ipynb)**
- The report for this part of the project: **[aae_dimensionality_reduction.pdf](aae_dimensionality_reduction.pdf)**

## Method

The dimensionality-reduction model extends the semi-supervised AAE with a learned matrix of cluster heads `WC`. The encoder predicts:

- `z_cat`: a categorical distribution over clusters/classes,
- `z_style`: a continuous low-dimensional style vector.

The final embedding used by the decoder is:

```python
z = z_cat @ WC + z_style
```

This makes the learned representation suitable for direct 2D visualization when `latent_dim_style=2`, or for further projection with methods such as t-SNE when using a higher-dimensional style space.

The implementation also adds a cluster-head regularizer that penalizes cluster heads that are closer than a chosen margin `eta`. This encourages the learned latent space to separate digit groups more clearly.

## Results

The most meaningful 2D embeddings were obtained in the semi-supervised setting with `eta=100`. With 1000 labeled MNIST samples, the model recovered visible digit clusters and reached 93.6% test accuracy after 100 epochs. With only 100 labeled samples, the embedding became more overlapping and reached 74.8% test accuracy, showing that the dimensionality-reduction AAE is sensitive to the amount of supervision and training budget.

<table>
<tr>
<td align="center"><img src="results/2D_1000_labeled.png" width="400"/><br/>1000 labeled samples</td>
<td align="center"><img src="results/2D_100_labeled.png" width="400"/><br/>100 labeled samples</td>
</tr>
</table>

## Installation

Clone the repo:

```bash
git clone https://github.com/rowdeygoos/adversarial-autoencoders-dimensionality-reduction.git
cd adversarial-autoencoders-dimensionality-reduction
```

Install dependencies with:

```bash
pip install -r requirements.txt
```

The implementation and notebook live in the root folder, so the notebook can import `dimensionality_reduction` directly.

Key dependencies:

- `torch >= 2.6.0`
- `torchvision >= 0.21.0`
- `numpy >= 2.2.5`
- `pandas >= 2.2.3`
- `matplotlib >= 3.10.1`
- `tensorboard >= 2.19.0`
- `scikit-learn == 1.6.1`
- `scipy >= 1.15.0`
- `notebook >= 7.4.1, < 8.0.0`
- `jupyter >= 1.1.1, < 2.0.0`
- `ipykernel >= 6.29.5, < 7.0.0`
- `tqdm`

## Usage

### 1. Define model options

```python
import torch
from torch import nn

from dimensionality_reduction import SemiSupervisedAutoEncoderOptions, DimensionalityReductionAAE

options = SemiSupervisedAutoEncoderOptions(
    input_dim=784,
    ae_hidden_dim=1000,
    disc_hidden_dim=1000,
    latent_dim_categorical=10,
    latent_dim_style=2,
    recon_loss_fn=nn.MSELoss(),
    init_recon_lr=0.01,
    semi_supervised_loss_fn=nn.CrossEntropyLoss(),
    init_semi_sup_lr=0.1,
    init_gen_lr=0.1,
    init_disc_categorical_lr=0.1,
    init_disc_style_lr=0.1,
    use_decoder_sigmoid=False,
    device="cuda" if torch.cuda.is_available() else "cpu",
)

model = DimensionalityReductionAAE(options, eta=100, lambda_ch=1)
```

### 2. Prepare data loaders

Use standard PyTorch `DataLoader`s for MNIST:

- `train_labeled_loader` for the labeled subset,
- `train_unlabeled_loader` for reconstruction and adversarial regularization,
- `val_loader` or `test_loader` for evaluation and visualization.

### 3. Train

```python
model.train_mbgd_2(
    train_labeled_loader=train_labeled_loader,
    train_unlabeled_loader=train_unlabeled_loader,
    val_loader=val_loader,
    epochs=100,
    result_folder="dimensionality_reduction_results/epochs_100_clusters_10_eta_100_labeled_100_latentStyle_2_run_1",
    prior_std=1.0,
    add_gaussian_noise=True,
)
```

### 4. Embed and visualize data

```python
model.eval()
z = model.embed(x_batch)
```

For `latent_dim_style=2`, the embeddings can be plotted directly as a 2D scatter plot colored by digit label. The experiment notebook includes the full plotting code.

## Project Collaborators

This codebase contains the dimensionality-reduction part that I implemented for a group project at TU Delft for the **Generative Modelling - DSAIT4030** course.

The collaborators in the project were:

- Goos, Rowdey (TU Delft)
- Latała, Franciszek (TU Delft)
- Łodziński, Maciej (TU Delft)
- Page, Henry (TU Delft)
- Savvidi, Danae (TU Delft)
