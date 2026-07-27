"""
Usage: python main.py --dataset CIFAR [--debug] [other flags, see args_define()]
Per-dataset hyperparameters (backbone, feature_dim, word_length, ...) come from config.
"""

import argparse
import datetime
import sys
from pathlib import Path
from tempfile import mkdtemp
import torch

from base.utils import param_count, display_loss, Logger
from base.evaluation import extract_features, safe_first, train_classifier, evaluate_classifier
from config import get_dataloader_train, get_dataloader_eval, configurations, set_seeds
import MHNG as MHNG


def args_define():
    parser = argparse.ArgumentParser(description='Metropolis-Hastings Naming Game.')
    parser.add_argument('--Note', type=str, default='TFM self+cross attention')
    parser.add_argument('--EmCom', type=str, default='EmCom', help='EmCom, NoCom, AllAccept')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dataset', default='CIFAR',
                        choices=['MNIST', 'FashionMNIST', 'CIFAR', 'CIFAR100', 'ImageNet100', 'COCO'])
    parser.add_argument('--num-workers', type=int, default=5, help='12 or 18 or 24')
    parser.add_argument('--eval-epochs', type=int, default=1, help='number of epochs [default: 100]')
    parser.add_argument('--interval-saved', type=int, default=50, help='interval for saving models')
    parser.add_argument('--run-path', type=str, default=None, help='directory for saving models')
    parser.add_argument('--debug', type=bool, default=False, help='debug vs running')
    args = parser.parse_args()
    return args


def initialize(args):
    configurations(args)

    if args.debug:
        args.epochs = 2
        args.eval_epochs = 2

    runId = args.dataset + '-' + datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    experiment_dir = Path('experiments/')
    experiment_dir.mkdir(parents=True, exist_ok=True)
    runPath = mkdtemp(prefix=runId, dir=str(experiment_dir))
    sys.stdout = Logger('{}/run.log'.format(runPath))
    print('Expt:', runPath)
    print('RunID:', runId)
    return runPath


def evaluate(args, model, eval_dataloader_train, eval_dataloader_test, device,
             softLang=True, hardLang=True, eval_latent=False):
    """Post-training probe: for each agent, extract its emergent-language,
    then fit a linear classifier on the train split and report top-1 test accuracy.
    A high sign accuracy means the emergent messages are informative about object class.
    """
    (train_labels, train_latent1, train_sign1, train_latent2, train_sign2) = (
        extract_features(model, eval_dataloader_train, device, softLang=softLang, hardLang=hardLang))
    print('Finish extract train features')

    (test_labels, test_latent1, test_sign1, test_latent2, test_sign2) = (
        extract_features(model, eval_dataloader_test, device, softLang=softLang, hardLang=hardLang))
    print('Finish extract test features')

    # Put lats/signs into lists
    train_latents = [train_latent1, train_latent2]
    train_signs = [train_sign1, train_sign2]
    test_latents = [test_latent1, test_latent2]
    test_signs = [test_sign1, test_sign2]

    for agent_idx in range(2):
        # --- sign classifier ---
        tr_sign = train_signs[agent_idx]
        te_sign = test_signs[agent_idx]

        classifier_sign = train_classifier(features=tr_sign, labels=train_labels, num_classes=args.num_classes,
                                           device=device, epochs=args.eval_epochs)
        acc_sign = evaluate_classifier(classifier=classifier_sign, features=te_sign,
                                       labels=test_labels, device=device, max_k=1)
        print(f"Accuracy of {chr(ord('A') + agent_idx)} (sign): {safe_first(acc_sign)}")

        if eval_latent:
            tr_lat = train_latents[agent_idx]
            te_lat = test_latents[agent_idx]

            classifier_latent = train_classifier(features=tr_lat, labels=train_labels, num_classes=args.num_classes,
                                                 device=device, epochs=args.eval_epochs)
            acc_latent = evaluate_classifier(classifier=classifier_latent, features=te_lat,
                                             labels=test_labels, device=device, max_k=1)
            print(f"Accuracy of {chr(ord('A') + agent_idx)} (latent): {safe_first(acc_latent)}")


def get_model(args):
    model = MHNG.MHNG(dataset=args.dataset, feature_dim=args.feature_dim,
                      word_length=args.word_length, dictionary_size=args.dictionary_size,
                      backbone1=args.backbone1, backbone2=args.backbone2,
                      pretrained_backbone=args.pretrained_backbone, freeze_backbone=args.freeze_backbone)
    return model


if __name__ == "__main__":
    # 1) parse CLI flags + fill dataset-specific hyperparameters,
    # 2) build model + data,
    # 3) run MHNG training (see MHNG.train),
    # 4) probe the resulting messages/latents with a linear classifier.
    args = args_define()
    args.run_path = initialize(args) + '/'
    print(args)
    set_seeds(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = get_model(args)
    model.to(device)
    #print(model)
    print('Model Size: {}'.format(param_count(model)))

    # Training
    train_dataloader, saved = get_dataloader_train(args)
    loss_history = MHNG.train(model=model, dataloader=train_dataloader, learning_rate=args.learning_rate, device=device,
                         epochs=args.epochs, save_interval=args.interval_saved, save_prefix=saved)

    if loss_history is not None:
        display_loss(loss_history, save_path=args.run_path+'loss.png')
    print('--------------------')

    # Evaluating
    eval_dataloader_train, eval_dataloader_test = get_dataloader_eval(args)
    evaluate(args, model, eval_dataloader_train, eval_dataloader_test, device, softLang=True, hardLang=True)
