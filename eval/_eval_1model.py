import argparse
import numpy as np
import torch
from config import get_dataloader_eval, configurations
from main import get_model
from base.evaluation import extract_features, train_classifier, evaluate_classifier


def cosine_similarity(emb1, emb2):
    """
    emb1, emb2: (N, L, D)
    return: (N,)
    """
    N = emb1.shape[0]

    # flatten sequence
    v1 = emb1.reshape(N, -1)
    v2 = emb2.reshape(N, -1)

    dot = np.sum(v1 * v2, axis=1)
    norm1 = np.linalg.norm(v1, axis=1)
    norm2 = np.linalg.norm(v2, axis=1)

    return dot / (norm1 * norm2 + 1e-8)


def overlap_coefficient(m1, m2):
    """
    m1, m2: (N, L)
    return: (N,)
    """
    N = m1.shape[0]
    overlap = np.zeros(N)

    for i in range(N):
        set1 = set(m1[i])
        set2 = set(m2[i])
        intersection = len(set1 & set2)
        overlap[i] = intersection / min(len(set1), len(set2))

    return overlap


def args_define():
    parser = argparse.ArgumentParser(description='Evaluate Top-k Accuracy.')
    parser.add_argument('--Note', type=str, default='Note')
    parser.add_argument('--EmCom', type=str, default='EmCom', help='EmCom, NoCom, SSL')
    parser.add_argument('--num-workers', type=int, default=8, help='12 or 18 or 24')
    parser.add_argument('--dataset', default='ImageNet100',
                        choices=['CIFAR', 'MNIST', 'FashionMNIST', 'ImageNet100'])
    parser.add_argument('--eval-epochs', type=int, default=50, help='number of epochs [default: 100]')
    parser.add_argument('--debug', type=bool, default=False, help='debug vs running')
    args = parser.parse_args()
    return args


def evaluate_model(args, train_path:str,
                   accuracy:bool=True, eval_latent=False, cosine:bool=True, overlap:bool=True):
    print(f"\n=== Evaluating {train_path} ===")
    model = get_model(args)
    model.to(device)
    state_dict = torch.load(train_path, map_location=device)
    load_result = model.load_state_dict(state_dict)
    print(f"Successfully loaded model from: {train_path}")
    print(load_result)

    eval_dataloader_train, eval_dataloader_test = get_dataloader_eval(args)

    if accuracy:
        (train_labels, train_latent1, train_sign1, train_latent2, train_sign2) = (
            extract_features(model, eval_dataloader_train, device, softLang=False, hardLang=True))
        print('Finish extract train features')

        (test_labels, test_latent1, test_sign1, test_latent2, test_sign2) = (
            extract_features(model, eval_dataloader_test, device, softLang=False, hardLang=True))
        print('Finish extract test features')

        classifier_sign1 = train_classifier(features=train_sign1, labels=train_labels, num_classes=args.num_classes,
                                            device=device, epochs=args.eval_epochs)
        classifier_sign2 = train_classifier(features=train_sign2, labels=train_labels, num_classes=args.num_classes,
                                            device=device, epochs=args.eval_epochs)
        acc_sign1 = evaluate_classifier(classifier=classifier_sign1, features=test_sign1,
                                        labels=test_labels, device=device, max_k=1)
        acc_sign2 = evaluate_classifier(classifier=classifier_sign2, features=test_sign2,
                                        labels=test_labels, device=device, max_k=1)

        print(f"Accuracy of A (sign): {acc_sign1[0]:.4f}")
        print(f"Accuracy of B (sign): {acc_sign2[0]:.4f}")

        if eval_latent:
            classifier_latent1 = train_classifier(features=train_latent1, labels=train_labels,
                                                  num_classes=args.num_classes, device=device, epochs=args.eval_epochs)
            classifier_latent2 = train_classifier(features=train_latent2, labels=train_labels,
                                                  num_classes=args.num_classes, device=device,
                                                  epochs=args.eval_epochs)
            acc_latent1 = evaluate_classifier(classifier=classifier_latent1, features=test_latent1,
                                              labels=test_labels, device=device, max_k=1)
            acc_latent2 = evaluate_classifier(classifier=classifier_latent2, features=test_latent2,
                                              labels=test_labels, device=device, max_k=1)

            print(f"Accuracy of A (latent): {acc_latent1[0]:.4f}")
            print(f"Accuracy of B (latent): {acc_latent2[0]:.4f}")

    if cosine:
        (_, _, test_sign1_soft, _, test_sign2_soft) = (
            extract_features(model, eval_dataloader_test, device, softLang=False, hardLang=True))
        print('Finish extract test features')

        cosine = cosine_similarity(test_sign1_soft, test_sign2_soft).mean()
        print(f"Cosine Similarity: {cosine}")

    if overlap:
        (_, _, test_sign1_token, _, test_sign2_token) = (
            extract_features(model, eval_dataloader_test, device, softLang=False, hardLang=False))
        print('Finish extract test features')

        overlap = overlap_coefficient(test_sign1_token, test_sign2_token).mean()
        print(f"Overlap Coefficient: {overlap}")


if __name__ == "__main__":
    trained_model_path = f'../experiments/ImageNet100-2026-06-04/_ImageNet100_180.pth'
    args = args_define()
    args.dataset = 'ImageNet100'
    configurations(args)
    print(args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    evaluate_model(args, train_path=trained_model_path,
                   accuracy=True, eval_latent=False, cosine=True, overlap=True)
