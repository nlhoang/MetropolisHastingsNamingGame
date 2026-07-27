import argparse

import numpy as np
import torch
import matplotlib.pyplot as plt
from datasets import load_dataset
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, MDS
from sklearn.metrics.pairwise import cosine_distances
from base.dataloader import ImageNet100Dataset, GenericCIFARDataset, GenericMNISTDataset
from main import set_seeds, get_model
from config import configurations
from base.evaluation import extract_features
PATH = '/home/nlhoang/MachineLearning/data/'


def args_define():
    parser = argparse.ArgumentParser(description='Display latent embeddings with PCA/t-SNE.')
    parser.add_argument('--Note', type=str, default='Note')
    parser.add_argument('--EmCom', type=str, default='EmCom', help='EmCom, NoCom, freezePerception')
    parser.add_argument('--num-workers', type=int, default=8, help='12 or 18 or 24')
    parser.add_argument('--dataset', default='CIFAR', choices=['CIFAR', 'MNIST', 'FashionMNIST'])
    parser.add_argument('--eval-epochs', type=int, default=50, help='number of epochs [default: 100]')
    parser.add_argument('--interval-saved', type=int, default=1, help='interval for saving models')
    parser.add_argument('--debug', type=bool, default=False, help='debug vs running')
    args = parser.parse_args()
    return args


def select_per_class(_labels,
                     _latent1, _sign1,
                     _latent2, _sign2,
                     selected=100, n_classes=10):
    _labels = np.asarray(_labels)
    _latent1 = np.asarray(_latent1)
    _sign1 = np.asarray(_sign1)
    _latent2 = np.asarray(_latent2)
    _sign2 = np.asarray(_sign2)

    selected_indices = []

    for digit in range(n_classes):
        digit_idx = np.where(_labels == digit)[0]

        if len(digit_idx) < selected:
            raise ValueError(
                f"Class {digit} has only {len(digit_idx)} samples, "
                f"but selected={selected}"
            )

        selected_indices.extend(digit_idx[:selected])

    selected_indices = np.array(selected_indices)

    labels_sub = _labels[selected_indices]
    latent1_sub = _latent1[selected_indices]
    sign1_sub = _sign1[selected_indices]
    latent2_sub = _latent2[selected_indices]
    sign2_sub = _sign2[selected_indices]

    return (labels_sub,
            latent1_sub, sign1_sub,
            latent2_sub, sign2_sub)


def _scatter_2d(ax, X2d, y, title: str):
    classes = np.unique(y)
    num_classes = len(classes)
    cmap = plt.get_cmap("tab10", num_classes)

    for i, cls in enumerate(classes):
        idx = y == cls
        ax.scatter(
            X2d[idx, 0],
            X2d[idx, 1],
            s=8,
            alpha=0.8,
            label=str(cls),
            color=cmap(i)
        )

    ax.set_title(title, fontsize=16)
    ax.set_xticks([])
    ax.set_yticks([])

    ax.legend(
        title="Labels",
        markerscale=2,
        fontsize=9,
        loc="center left",
        bbox_to_anchor=(-0.15, 0.5)
    )


def _MDS(z_np, y_np, name: str, metric: str = "cosine", random_state: int = 1,
         n_init: int = 4, max_iter: int = 300):
    """
    2D MDS visualization.
    - metric="euclidean": run MDS directly on z_np
    - metric="cosine": run MDS on precomputed cosine distance matrix
    """
    z_np = np.asarray(z_np)
    y_np = np.asarray(y_np)

    if metric == "cosine":
        D = cosine_distances(z_np)
        mds = MDS(
            n_components=2,
            random_state=random_state,
            dissimilarity="precomputed",
            n_init=n_init,
            max_iter=max_iter
        )
        z_2d = mds.fit_transform(D)
        title = f"{name}"
    elif metric == "euclidean":
        mds = MDS(
            n_components=2,
            random_state=random_state,
            n_init=n_init,
            max_iter=max_iter
        )
        z_2d = mds.fit_transform(z_np)
        title = f"{name}"
    else:
        raise ValueError("metric must be 'euclidean' or 'cosine'")

    fig, ax = plt.subplots(figsize=(6, 5))
    plt.subplots_adjust(left=0.25)
    _scatter_2d(ax, z_2d, y_np, title)
    plt.tight_layout()
    plt.show()


def _tSNE(z_np, y_np, name: str):
    tsne = TSNE(
        n_components=2,
        perplexity=30.0,
        init="pca",
        learning_rate="auto",
        random_state=1,
        verbose=0
    )
    z_tsne = tsne.fit_transform(z_np)

    fig, ax = plt.subplots(figsize=(6, 5))
    plt.subplots_adjust(left=0.25)
    _scatter_2d(ax, z_tsne, y_np, name)
    plt.tight_layout()
    plt.show()


def _PCA(z_np, y_np, name: str):
    pca = PCA(n_components=2, random_state=1)
    z_pca = pca.fit_transform(z_np)

    fig, ax = plt.subplots(figsize=(6, 5))
    plt.subplots_adjust(left=0.25)
    _scatter_2d(ax, z_pca, y_np, name)
    plt.tight_layout()
    plt.show()


def _display(model, dataloader, device, softLang = True, hardLang=True,
             plot_pca=True, plot_tsne=True, plot_mds=True, setting='SSL'):
    model.eval()

    # --- Extract Features ---
    (test_labels, test_latent1, test_sign1, test_latent2, test_sign2) = (
        extract_features(model, dataloader, device, softLang=softLang, hardLang=hardLang))
    print('Finish extract test features')

    (labels_sub, latent1_sub, sign1_sub, latent2_sub, sign2_sub) = (
        select_per_class(test_labels, test_latent1, test_sign1, test_latent2, test_sign2,
                         selected=200, n_classes=10))

    if plot_tsne:
        _tSNE(latent1_sub, labels_sub, "t-SNE of Internal Reps. (Agent A) - " + setting)
        _tSNE(latent2_sub, labels_sub, "t-SNE of Internal Reps. (Agent B) - " + setting)
        _tSNE(sign1_sub, labels_sub, "t-SNE of EmLang (Agent A) - " + setting)
        _tSNE(sign2_sub, labels_sub, "t-SNE of EmLang (Agent B) - " + setting)

    if plot_pca:
        _PCA(latent1_sub, labels_sub, "PCA of Internal Reps. (Agent A) - " + setting)
        _PCA(latent2_sub, labels_sub, "PCA of Internal Reps. (Agent B) - " + setting)
        _PCA(sign1_sub, labels_sub, "PCA of EmLang (Agent A) - " + setting)
        _PCA(sign2_sub, labels_sub, "PCA of EmLang (Agent B) - " + setting)

    if plot_mds:
        _MDS(latent1_sub, labels_sub, "MDS of Internal Reps. (Agent A) - " + setting)
        _MDS(latent2_sub, labels_sub, "MDS of Internal Reps. (Agent B) - " + setting)
        _MDS(sign1_sub, labels_sub, "MDS of EmLang (Agent A) - " + setting)
        _MDS(sign2_sub, labels_sub, "MDS of EmLang (Agent B) - " + setting)


def display_main(args, device):
    if args.dataset == 'ImageNet100':
        ImgNet_select = [95, 35, 4, 70, 20, 48, 10, 51, 54, 15, 29, 67, 37, 50, 12, 49, 83, 11, 42, 66]
        full_dataset = load_dataset("clane9/imagenet-100")
        eval_dataset_test = ImageNet100Dataset(full_dataset['validation'], train=False, augmented=False,
                                                 selected_class=ImgNet_select)
        trained_model_path = f'experiments/_EC_SSNG-2-ImageNet100-2025-12-10-1000/SSNG-2_ImageNetHF100_200.pth'

    elif args.dataset == 'CIFAR':
        eval_dataset_test = GenericCIFARDataset(path=PATH, train=False, augmented=False,
                                                image_size=args.image_size, name="CIFAR10")
        trained_model_path = f'../experiments/CIFAR-2026-03-01/_CIFAR_100.pth'

    elif args.dataset == 'FashionMNIST':
        eval_dataset_test = GenericMNISTDataset(path=PATH, train=False, augmented=False, n_views=2, name="FashionMNIST")
        trained_model_path = f'../experiments/FashionMNIST-2026-02-27-s42/_FashMNIST_100.pth'

    elif args.dataset == 'MNIST':
        eval_dataset_test = GenericMNISTDataset(path=PATH, train=False, augmented=False, n_views=2, name="MNIST")
        trained_model_path = f'../experiments/MNIST-2026-02-10-tfmdec/_MNIST_100.pth'

    print('Dataset length: ', len(eval_dataset_test))
    dataloader = DataLoader(eval_dataset_test, batch_size=args.batch_size, shuffle=False, pin_memory=True,
                                 num_workers=args.num_workers, persistent_workers=True)
    print(f"\n=== Evaluating {trained_model_path} ===")

    model = get_model(args)
    model.to(device)
    model.load_state_dict(torch.load(trained_model_path, map_location=device))
    _display(model, dataloader, device,
             plot_tsne=True, plot_pca=True, plot_mds=True, setting='MHNG')


if __name__ == "__main__":
    args = args_define()
    configurations(args)
    print(args)
    set_seeds(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    display_main(args, device)
