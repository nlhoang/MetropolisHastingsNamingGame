import argparse
import csv
import torch

from config import get_dataloader_eval, configurations, set_seeds
from base.evaluation import extract_features, train_classifier, evaluate_classifier
from main import get_model


def args_define():
    parser = argparse.ArgumentParser(description='Evaluate Top-k Accuracy.')
    parser.add_argument('--Note', type=str, default='Note')
    parser.add_argument('--EmCom', type=str, default='EmCom', help='EmCom, NoCom, freezePerception')
    parser.add_argument('--num-workers', type=int, default=8, help='12 or 18 or 24')
    parser.add_argument('--dataset', default='CIFAR', choices=['CIFAR', 'ImageNet100'])
    parser.add_argument('--eval-epochs', type=int, default=50, help='number of epochs [default: 100]')
    parser.add_argument('--interval-saved', type=int, default=1, help='interval for saving models')
    parser.add_argument('--debug', type=bool, default=False, help='debug vs running')
    args = parser.parse_args()
    return args


def calculate_accuracy(args, eval_latent=True, softLang=True, hardLang=True,
                       save_path="CIFAR_acc_MHNG.csv"):
    # Prepare CSV file
    with open(save_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Acc_A_latent", "Acc_A_sign", "Acc_B_latent", "Acc_B_sign"])
        f.flush()

        # loop over all checkpoints
        for i in range(0, 201, 10): #for i in range(1, 11):
            #trained_model_path = f'../experiments/MNIST-2026-02-17-MLP/_MNIST_{i}.pth'
            #trained_model_path = f'../experiments/FashionMNIST-2026-02-27-tfmdec/_FashMNIST_{i}.pth'
            #trained_model_path = f'../experiments/KMNIST-2026-02-05/_KMNIST_{i}.pth'
            trained_model_path = f'../experiments/CIFAR-2026-05-20/_CIFAR_{i}.pth'
            print(f"\n=== Evaluating {trained_model_path} ===")

            model = get_model(args)
            model.to(device)
            model.load_state_dict(torch.load(trained_model_path, map_location=device))

            # --- Extract Features ---
            (train_labels, train_latent1, train_sign1, train_latent2, train_sign2) = (
                extract_features(model, eval_dataloader_train, device, softLang=softLang, hardLang=hardLang))
            print('Finish extract train features')

            (test_labels, test_latent1, test_sign1, test_latent2, test_sign2) = (
                extract_features(model, eval_dataloader_test, device, softLang=softLang, hardLang=hardLang))
            print('Finish extract test features')

            # --- Train Classifiers ---
            if eval_latent:
                classifier_latent1 = train_classifier(features=train_latent1, labels=train_labels,
                                                      num_classes=args.num_classes, device=device,
                                                      epochs=args.eval_epochs)
                classifier_latent2 = train_classifier(features=train_latent2, labels=train_labels,
                                                      num_classes=args.num_classes, device=device,
                                                      epochs=args.eval_epochs)
                acc_latent1 = evaluate_classifier(classifier=classifier_latent1, features=test_latent1,
                                                  labels=test_labels, device=device, max_k=1)
                acc_latent2 = evaluate_classifier(classifier=classifier_latent2, features=test_latent2,
                                                  labels=test_labels, device=device, max_k=1)
                print(f"Accuracy of A (latent): {acc_latent1[0]:.4f}")
                print(f"Accuracy of B (latent): {acc_latent2[0]:.4f}")


            classifier_sign1 = train_classifier(features=train_sign1, labels=train_labels,
                                                num_classes=args.num_classes, device=device, epochs=args.eval_epochs)
            classifier_sign2 = train_classifier(features=train_sign2, labels=train_labels,
                                                num_classes=args.num_classes, device=device, epochs=args.eval_epochs)
            acc_sign1 = evaluate_classifier(classifier=classifier_sign1, features=test_sign1,
                                            labels=test_labels, device=device, max_k=1)
            acc_sign2 = evaluate_classifier(classifier=classifier_sign2, features=test_sign2,
                                            labels=test_labels, device=device, max_k=1)

            print(f"Accuracy of A (sign): {acc_sign1[0]:.4f}")
            print(f"Accuracy of B (sign): {acc_sign2[0]:.4f}")

            # Write row to CSV
            if eval_latent:
                writer.writerow([f"{i}", acc_latent1[0], acc_sign1[0], acc_latent2[0], acc_sign2[0]])
            else:
                writer.writerow([f"{i}", 0, acc_sign1[0], 0, acc_sign2[0]])
            f.flush()


if __name__ == "__main__":
    args = args_define()
    configurations(args)
    print(args)
    set_seeds(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    eval_dataloader_train, eval_dataloader_test = get_dataloader_eval(args)
    calculate_accuracy(args, eval_latent=False, softLang=False, hardLang=True)

#------------------------
