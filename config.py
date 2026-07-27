"""
Per-dataset hyperparameters and dataloader construction for main.py.

`configurations(args)` fills in the model/training hyperparameters (backbone choice, feature_dim, word_length,
dictionary_size, batch_size, ...);
`get_dataloader_train`/`get_dataloader_eval` build the datasets/dataloaders.
"""

import random
import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

from base.dataloader import GenericMNISTDataset, GenericCIFARDataset, ImageNet100Dataset, GenericCOCODataset


path = '/home/nlhoang/MachineLearning/data/'  # NOTE: local path -- change to your own dataset root before running
ImgNet_select = [95, 35, 4, 70, 20, 48, 10, 51, 54, 15, 29, 67, 37, 50, 12, 49, 83, 11, 42, 66]  # 20 ImageNet-100 classes used for the reduced-class ImageNet100 setting


def configurations(args):
    if args.dataset in ['FashionMNIST', 'MNIST']:
        args.image_size = 28
        args.backbone1 = 'generic-mlp-MNIST-1'
        args.backbone2 = 'generic-cnn-MNIST-1'
        args.feature_dim = 512
        args.latent_dim = 256
        args.variable_dim = 128
        args.num_classes = 10
        args.batch_size = 128
        args.learning_rate = 0.01
        args.epochs = 100
        args.word_length = 10
        args.dictionary_size = 100
        args.pretrained_backbone = False
        args.freeze_backbone = False

    elif args.dataset in ['KMNIST']:
        args.image_size = 28
        args.backbone1 = 'generic-mlp-MNIST-2'
        args.backbone2 = 'generic-cnn-MNIST-2'
        args.feature_dim = 512
        args.latent_dim = 256
        args.variable_dim = 128
        args.num_classes = 10
        args.batch_size = 128
        args.learning_rate = 0.01
        args.epochs = 100
        args.word_length = 10
        args.dictionary_size = 100
        args.pretrained_backbone = False
        args.freeze_backbone = False

    elif args.dataset in ['CIFAR', 'CIFAR100']:
        args.image_size = 224
        args.backbone1 = 'resnet18'
        args.backbone2 = 'resnet34'
        args.feature_dim = 512
        args.latent_dim = 2048
        args.variable_dim = 256
        args.num_classes = 10
        args.batch_size = 256
        args.learning_rate = 0.05
        args.epochs = 1000
        args.word_length = 10
        args.dictionary_size = 100
        args.pretrained_backbone = False
        args.freeze_backbone = False
        args.dif_augmented = False

    elif args.dataset in ['ImageNet100', 'COCO']:
        args.image_size = 224
        args.backbone1 = 'resnet18'
        args.backbone2 = 'resnet34'
        args.feature_dim = 512
        args.latent_dim = 2048
        args.variable_dim = 512
        args.num_classes = 20
        args.batch_size = 128
        args.learning_rate = 0.02
        args.epochs = 200
        args.word_length = 10
        args.dictionary_size = 1000
        args.pretrained_backbone = True
        args.freeze_backbone = False

    else:
        print('Unknown dataset:', args.dataset)


def get_dataloader_eval(args):
    # Build the (unaugmented) train/test dataloaders used for the post-training linear-probe evaluation
    if args.dataset == 'FashionMNIST':
        eval_dataset_train = GenericMNISTDataset(path=path, train=True, augmented=False,
                                                 n_views=2, name="FashionMNIST")
        eval_dataset_test = GenericMNISTDataset(path=path, train=False, augmented=False,
                                                n_views=2, name="FashionMNIST")
    elif args.dataset == 'MNIST':
        eval_dataset_train = GenericMNISTDataset(path=path, train=True, augmented=False,
                                                 n_views=2, name="MNIST")
        eval_dataset_test = GenericMNISTDataset(path=path, train=False, augmented=False,
                                                n_views=2, name="MNIST")

    elif args.dataset == 'CIFAR':
        eval_dataset_train = GenericCIFARDataset(path=path, train=True, augmented=False, image_size=args.image_size,
                                                 n_views=2, name="CIFAR10")
        eval_dataset_test = GenericCIFARDataset(path=path, train=False, augmented=False, image_size=args.image_size,
                                                n_views=2, name="CIFAR10")
    elif args.dataset == 'CIFAR100':
        eval_dataset_train = GenericCIFARDataset(path=path, train=True, augmented=False, image_size=args.image_size,
                                                 n_views=2, name="CIFAR100")
        eval_dataset_test = GenericCIFARDataset(path=path, train=False, augmented=False, image_size=args.image_size,
                                                n_views=2, name="CIFAR100")

    elif args.dataset == 'ImageNet100':
        full_dataset = load_dataset("clane9/imagenet-100")
        eval_dataset_train = ImageNet100Dataset(full_dataset['train'], train=False, augmented=False,
                                                  n_views=2, selected_class=ImgNet_select)
        eval_dataset_test = ImageNet100Dataset(full_dataset['validation'], train=False, augmented=False,
                                                 n_views=2, selected_class=ImgNet_select)

    elif args.dataset == 'COCO':
        eval_dataset_train = GenericCOCODataset(path=path, train=True, augmented=False,
                                                image_size=args.image_size, n_views=2,
                                                load_mode="image", split_train="train2017", split_eval="val2017")
        eval_dataset_test = GenericCOCODataset(path=path, train=False, augmented=False,
                                               image_size=args.image_size, n_views=2,
                                               load_mode="image", split_train="train2017", split_eval="val2017")

    elif args.dataset == 'KMNIST':
        eval_dataset_train = GenericMNISTDataset(path=path, train=True, augmented=False, name="KMNIST")
        eval_dataset_test = GenericMNISTDataset(path=path, train=False, augmented=False, name="KMNIST")

    else:
        print('Unknown dataset:', args.dataset)
        return None

    dataloader_train = DataLoader(eval_dataset_train, batch_size=args.batch_size, shuffle=False, pin_memory=True,
                                  num_workers=args.num_workers, persistent_workers=True)
    dataloader_test = DataLoader(eval_dataset_test, batch_size=args.batch_size, shuffle=False, pin_memory=True,
                                 num_workers=args.num_workers, persistent_workers=True)
    return dataloader_train, dataloader_test


def get_dataloader_train(args):
    # Build the (augmented) training dataloader
    if args.dataset == 'FashionMNIST':
        train_dataset = GenericMNISTDataset(path=path, train=True, n_views=2, name="FashionMNIST")
        saved = args.run_path + '_FashMNIST'
    elif args.dataset == 'MNIST':
        train_dataset = GenericMNISTDataset(path=path, train=True, n_views=2, name="MNIST")
        saved = args.run_path + '_MNIST'

    elif args.dataset == 'CIFAR':
        train_dataset = GenericCIFARDataset(path=path, train=True, image_size=args.image_size,
                                            augmented=True, dif_augmented=args.dif_augmented,
                                            n_views=2, name="CIFAR10")
        saved = args.run_path + '_CIFAR'
    elif args.dataset == 'CIFAR100':
        train_dataset = GenericCIFARDataset(path=path, train=True, image_size=args.image_size,
                                            augmented=True, dif_augmented=args.dif_augmented,
                                            n_views=2, name="CIFAR100")
        saved = args.run_path + '_CIFAR100'

    elif args.dataset == 'ImageNet100':
        full_dataset = load_dataset("clane9/imagenet-100")
        train_dataset = ImageNet100Dataset(full_dataset['train'], train=True, augmented=True,
                                             n_views=2, selected_class=ImgNet_select)
        saved = args.run_path + '_ImageNet100'

    elif args.dataset == "COCO":
        train_dataset = GenericCOCODataset(path=path, train=True, image_size=args.image_size,
                                           augmented=True, n_views=2,
                                           load_mode="image", split_train="train2017", split_eval="val2017")
        saved = args.run_path + "_COCO"

    elif args.dataset == 'KMNIST':
        train_dataset = GenericMNISTDataset(path=path, train=True, name="KMNIST")
        saved = args.run_path + '_KMNIST'

    else:
        print('Unknown dataset:', args.dataset)
        return None

    dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True,
                            num_workers=args.num_workers, persistent_workers=True)
    return dataloader, saved


def set_seeds(seed):
    if seed == -1:
        seed = random.randint(1, 100)
    torch.manual_seed(seed)
    np.random.seed(seed)
    print('Seed: {:.2g}'.format(seed))
