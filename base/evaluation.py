"""
Post-training evaluation: a "linear probe" over a trained MHNG model's representations.

`extract_features` runs a trained model over a dataset and collects each agent's latent and its emergent-language;
`train_classifier` / `evaluate_classifier` then fit a simple linear classifier on top and report top-k accuracy.
This measures how informative the emergent language / latents are about the ground-truth class label
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


def safe_first(x, default="-"):
    """Return x[0] if x is indexable and non-empty, otherwise default."""
    if x is None:
        return default
    try:
        return x[0]
    except (IndexError, TypeError):
        return default


def extract_features(model, dataloader, device, softLang=False, hardLang=True):
    """Collect the latent (`z1`/`z2`) and message representation.
    soft Gumbel/softmax probs (`softLang=True`), hard one-hot tokens (`hardLang=True`), or message otherwise.
    Signs are flattened to a single feature vector per sample for the downstream linear classifier.
    """
    model.eval()
    latent1, latent2 = [], []
    sign1, sign2 = [], []
    labels = []

    with torch.no_grad():
        for imgs, targets in tqdm(dataloader, desc="Extracting"):
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(device_type='cuda'):
                z1 = model.encoder1(imgs)
                probs1, onehot1, message1, _ = model.langCoder1.encoder(z1)
                tokens1 = probs1 if softLang else onehot1 if hardLang else message1
                if tokens1.dim() == 3:
                    tokens1 = tokens1.view(tokens1.size(0), -1)

                z2 = model.encoder2(imgs)
                probs2, onehot2, message2, _ = model.langCoder2.encoder(z2)
                tokens2 = probs2 if softLang else onehot2 if hardLang else message2
                if tokens2.dim() == 3:
                    tokens2 = tokens2.view(tokens2.size(0), -1)

            latent1.append(z1.contiguous().cpu())
            latent2.append(z2.contiguous().cpu())
            sign1.append(tokens1.contiguous().cpu())
            sign2.append(tokens2.contiguous().cpu())
            labels.append(targets.cpu())

    latent1 = torch.cat(latent1).numpy()
    latent2 = torch.cat(latent2).numpy()
    sign1 = torch.cat(sign1).numpy()
    sign2 = torch.cat(sign2).numpy()
    labels = torch.cat(labels).numpy()
    return labels, latent1, sign1, latent2, sign2


class Classifier(nn.Module):
    # Single linear layer used as the probe classifier
    def __init__(self, input_dim, num_classes):
        super(Classifier, self).__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        x = self.fc(x)
        return x


def train_classifier(features, labels, num_classes, device, epochs=100):
    # Fit a fresh linear `Classifier` on precomputed (features, labels) pairs via cross-entropy training.
    classifier = Classifier(features.shape[1], num_classes).to(device)

    optimizer = optim.Adam(classifier.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    dataset = TensorDataset(torch.tensor(features).float(), torch.tensor(labels).long())
    dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

    classifier.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = classifier(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        #print(f'====> Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(dataloader):.4f}')
    return classifier


def evaluate_classifier(classifier, features, labels, device, max_k=5, batch_size=128, verbose=False):
    # Evaluate a trained `classifier` and return top-k accuracy for every k in 1..max_k
    dataset = TensorDataset(torch.tensor(features, dtype=torch.float32),
                            torch.tensor(labels, dtype=torch.long))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    classifier.eval()
    num_classes = None
    correct_cumsum = None  # will hold cumulative correct counts for k=1..K
    total = 0

    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = classifier(inputs)  # [B, C]

        # set K per batch (in case max_k > C)
        if num_classes is None:
            num_classes = outputs.size(1)
            K = min(max_k, num_classes)
            correct_cumsum = torch.zeros(K, device=device, dtype=torch.long)

        # top-K indices
        _, topk_idx = torch.topk(outputs, k=K, dim=1)  # [B, K]

        # matches[b, j] = 1 if the true class is within top-(j+1) for sample b
        matches = topk_idx.eq(targets.unsqueeze(1))                # [B, K] bool
        cum_any = matches.cumsum(dim=1).clamp(max=1).to(torch.long)  # [B, K] 0/1

        # sum over batch → counts for each k
        correct_cumsum += cum_any.sum(dim=0)

        total += targets.size(0)

    # accuracies for k=1..K
    accuracies = (correct_cumsum.float() / total * 100.0).tolist()

    if verbose:
        for k, acc in enumerate(accuracies, start=1):
            print(f"Top-{k} Accuracy: {acc:.2f}%")

    return accuracies  # list of length K
