"""
All follow the same shape:
when `train=True` and `augmented=True`, `__getitem__` returns 2 independently augmented crops of the same image;
Otherwise it returns a single `(image, label)` pair, used for the post-training linear probe evaluation.
"""

import os
import random
from typing import Optional, Literal, Any, Dict, List
from PIL import Image, ImageFilter
from pycocotools.coco import COCO
from torch.utils.data import Dataset
from torchvision import transforms, datasets

PATH = '/home/nlhoang/MachineLearning/data'

#-----------------------------

class CropsTransform:
    """Take N random crops of one image as different views."""
    def __init__(self, base_transform, n_views=2):
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, x):
        return [self.base_transform(x) for _ in range(self.n_views)]


class GaussianBlur(object):
    """Gaussian blur augmentation in SimCLR https://arxiv.org/abs/2002.05709"""
    def __init__(self, sigma=None):
        if sigma is None:
            sigma = [.1, 2.]
        self.sigma = sigma

    def __call__(self, x):
        sigma = random.uniform(self.sigma[0], self.sigma[1])
        x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
        return x

#-----------------------------

class GenericMNISTDataset(Dataset):
    # MNIST / FashionMNIST / KMNIST, selected by `name` (all 28x28 grayscale)
    def __init__(self, path, train=True, augmented=True, n_views=2, name="MNIST"):
        self.train = train
        self.augmented = augmented
        if name == "MNIST":
            self.data = datasets.MNIST(root=path, train=train, download=True, transform=None)
        elif name == "FashionMNIST":
            self.data = datasets.FashionMNIST(root=path, train=train, download=True, transform=None)
        elif name == "KMNIST":
            self.data = datasets.KMNIST(root=path, train=train, download=True, transform=None)
        else:
            raise ValueError(f"Unknown dataset name: {name}")

        if self.augmented:
            self.transform = CropsTransform(transforms.Compose([
                transforms.RandomResizedCrop(size=28, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
                transforms.ToTensor(),
                #transforms.Normalize(mean=[0.5], std=[0.5])
            ]), n_views=n_views)

        else:
            self.transform = transforms.Compose([
                transforms.Resize(28),
                transforms.CenterCrop(28),
                transforms.ToTensor(),
                #transforms.Normalize(mean=[0.5], std=[0.5])
            ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img, target = self.data[idx]

        if self.train and self.augmented:
            views = self.transform(img)
            return views
        else:
            img = self.transform(img)
            return img, target

#-----------------------------

class GenericCIFARDataset(Dataset):
    # CIFAR-10 / CIFAR-100
    STATS = {
        "CIFAR10": {
            "mean": [0.4914, 0.4822, 0.4465],
            "std": [0.247, 0.243, 0.261],
            "cls": datasets.CIFAR10,
        },
        "CIFAR100": {
            "mean": [0.5071, 0.4867, 0.4408],
            "std": [0.2675, 0.2565, 0.2761],
            "cls": datasets.CIFAR100,
        },
    }

    def __init__(self, path, train=True, augmented=True, dif_augmented=True,
                 name="CIFAR10", image_size=224, n_views=2):
        self.train = train
        self.augmented = augmented

        info = self.STATS[name]
        mean, std = info["mean"], info["std"]
        ds_cls = info["cls"]
        self.data = ds_cls(root=path, train=train, download=True, transform=None)

        if self.augmented:
            self.transform = CropsTransform(transforms.Compose([
                transforms.RandomResizedCrop(size=image_size, scale=(0.2, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([
                    transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
                ], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std)
            ]), n_views=n_views)

        else:
            self.transform = transforms.Compose([
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std)
            ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img, target = self.data[idx]

        if self.train and self.augmented:
            views = self.transform(img)
            return views
        else:
            img = self.transform(img)
            return img, target

# -----------------------------

class ImageNet100Dataset(Dataset):
    def __init__(self, hf_dataset, train=True, augmented=True, n_views=2, selected_class=None):
        """
        hf_dataset: HuggingFace dataset split (train or val)
        train: True for training mode
        augmented: True for SimCLR-style augmentation
        selected_class: list of original label IDs to keep (e.g. 20 classes)
                        If None, keep all 100 classes.
        select20 = [95, 35, 4, 70, 20, 48, 10, 51, 54, 15, 29, 67, 37, 50, 12, 49, 83, 11, 42, 66]
        """
        self.train = train
        self.augmented = augmented

        # -------------------------------
        # 1. Filter dataset by selected class
        # -------------------------------
        if selected_class is not None:
            selected_class = sorted(selected_class)               # sort class IDs
            self.class_map = {orig: new for new, orig in enumerate(selected_class)}
            # Keep only samples whose label is in selected_class
            self.filtered_indices = [
                i for i, item in enumerate(hf_dataset)
                if item["label"] in self.class_map
            ]
        else:
            self.class_map = None
            self.filtered_indices = list(range(len(hf_dataset)))

        self.dataset = hf_dataset

        # -------------------------------
        # 2. Define transforms
        # -------------------------------
        if self.augmented:
            self.transform = CropsTransform(transforms.Compose([
                transforms.Resize(256),
                transforms.RandomResizedCrop(224, scale=(0.2, 1.0), interpolation=Image.BICUBIC),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([
                    transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
                ], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                GaussianBlur(sigma=[0.1, 2.0]),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ]), n_views=n_views)
        else:
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.filtered_indices)

    def __getitem__(self, idx):
        real_idx = self.filtered_indices[idx]
        item = self.dataset[real_idx]

        img = item['image']

        # Ensure PIL Image and convert to RGB
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert('RGB')

        # ------------------------------------
        # Remap label (old -> new)
        # ------------------------------------
        label = item["label"]
        if self.class_map is not None:
            label = self.class_map[label]   # new label 0..len(selected_class)-1

        if self.train and self.augmented:
            views = self.transform(img)
            return views
        else:
            img = self.transform(img)
            return img, label

#-----------------------------

ReturnMode = Literal["image", "text", "both"]
Split = Literal["train2017", "val2017", "test2017"]
LoadMode = Literal["image", "caption", "both"]

class GenericCOCODataset(Dataset):
    """
    COCO 2017 loader with 3 modes:
      - load_mode="image": for SimSiam/SSL (supports multi-view augmentation)
      - load_mode="caption": for GPT2 caption training
      - load_mode="both": for CLIP/JEA-like training

    Folder layout:
      root/
        train2017/
        val2017/
        test2017/
        annotations/
          captions_train2017.json
          captions_val2017.json
    """

    def __init__(
        self,
        path: str,
        train: bool = True,
        augmented: bool = True,
        image_size: int = 224,
        n_views: int = 2,
        load_mode: LoadMode = "image",
        split_train: str = "train2017",
        split_eval: str = "val2017",
        caption_strategy: Literal["random", "first"] = "random",
        tokenizer: Optional[Any] = None,
        max_length: int = 64,
        image_transform: Optional[Any] = None,
        seed: Optional[int] = None,
    ):
        path = path + 'COCO/'
        self.path = path
        self.train = train
        self.augmented = augmented
        self.image_size = image_size
        self.n_views = n_views
        self.load_mode = load_mode
        self.caption_strategy = caption_strategy
        self.tokenizer = tokenizer
        self.max_length = max_length

        if seed is not None:
            random.seed(seed)

        # Match your CIFAR "train=True/False" behavior:
        # - train=True -> use split_train (train2017)
        # - train=False -> use split_eval (val2017)
        self.split = split_train if train else split_eval
        self.images_dir = os.path.join(path, self.split)

        # Captions only exist for train2017 / val2017
        ann_dir = os.path.join(path, "annotations")
        cap_json = os.path.join(ann_dir, f"captions_{self.split}.json")
        self.has_captions = (
                load_mode in ("caption", "both")
                and os.path.exists(cap_json)
        )

        self.coco = None
        self.img_ids: List[int] = []
        self.id_to_caps: Dict[int, List[str]] = {}

        if self.has_captions:
            self.coco = COCO(cap_json)
            self.img_ids = list(self.coco.imgs.keys())
            for ann in self.coco.anns.values():
                img_id = ann["image_id"]
                self.id_to_caps.setdefault(img_id, []).append(ann["caption"])
            # keep only those with captions (should be all, but safe)
            self.img_ids = [i for i in self.img_ids if i in self.id_to_caps]
        else:
            # If you try load_mode caption/both without captions: error
            if self.load_mode in ("caption", "both"):
                raise ValueError(
                    f"No captions file found at {cap_json}. "
                    f"Use train2017/val2017 captions, or load_mode='image'."
                )
            if not os.path.isdir(self.images_dir):
                raise FileNotFoundError(f"Missing images dir: {self.images_dir}")
            self.files = sorted([
                f for f in os.listdir(self.images_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])

        # Default image transforms (ImageNet stats)
        if image_transform is not None:
            self.transform = image_transform
        else:
            if self.augmented:
                base = transforms.Compose([
                    transforms.RandomResizedCrop(size=image_size, scale=(0.2, 1.0)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomApply([
                        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
                    ], p=0.8),
                    transforms.RandomGrayscale(p=0.2),
                    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225]),
                ])
                # Use your existing multi-view wrapper
                self.transform = CropsTransform(base, n_views=n_views)
            else:
                self.transform = transforms.Compose([
                    transforms.Resize(image_size),
                    transforms.CenterCrop(image_size),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225]),
                ])

    def __len__(self):
        if self.has_captions:
            return len(self.img_ids)
        return len(self.files)

    def _load_image(self, img_path: str) -> Image.Image:
        return Image.open(img_path).convert("RGB")

    def _get_caption(self, img_id: int) -> str:
        caps = self.id_to_caps[img_id]
        if self.caption_strategy == "random":
            return random.choice(caps)
        return caps[0]

    def _tokenize(self, caption: str):
        if self.tokenizer is None:
            return caption
        return self.tokenizer(
            caption,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

    def __getitem__(self, idx: int):
        # ---- train/val with captions ----
        if self.has_captions:
            img_id = self.img_ids[idx]
            info = self.coco.loadImgs(img_id)[0]
            file_name = info["file_name"]
            img_path = os.path.join(self.images_dir, file_name)

            # caption only (GPT2)
            if self.load_mode == "caption":
                cap = self._get_caption(img_id)
                return self._tokenize(cap)

            # image needed for image or both
            img = self._load_image(img_path)

            if self.train and self.augmented:
                views = self.transform(img)  # list of tensors
                if self.load_mode == "image":
                    return views
                cap = self._get_caption(img_id)
                return views, self._tokenize(cap)

            else:
                img_t = self.transform(img)  # tensor
                if self.load_mode == "image":
                    return img_t, img_id
                cap = self._get_caption(img_id)
                return img_t, self._tokenize(cap), img_id

        # ---- no captions (e.g., test2017 image-only) ----
        file_name = self.files[idx]
        img_path = os.path.join(self.images_dir, file_name)
        img = self._load_image(img_path)

        if self.train and self.augmented:
            views = self.transform(img)
            return views

        img_t = self.transform(img)
        return img_t, file_name
