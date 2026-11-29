import argparse
import csv
import os

import hickle as hkl
import torch

from CIFAR10.model_rfa_2 import Net


def load_forward_weights(run_name, output_root="weight_dumps"):
    weights_path = os.path.join(output_root, run_name, "forward_weights.hkl")
    saved_weights = hkl.load(weights_path)
    layer_keys = sorted(
        saved_weights,
        key=lambda key: int(key.removeprefix("layer_")),
    )
    return [
        torch.as_tensor(saved_weights[key], dtype=torch.float64)
        for key in layer_keys
    ]


def average_adjacent_singular_vector_cosines(weights):
    """Return mean absolute cosine coupling for each adjacent layer pair."""
    means, _ = adjacent_singular_vector_statistics(weights)
    return means


def adjacent_singular_vector_statistics(weights):
    """Return mean and population std of absolute cosine values."""
    means = []
    standard_deviations = []

    for layer_index, (weight_i, weight_next) in enumerate(
        zip(weights, weights[1:]),
        start=1,
    ):
        left_vectors, _, _ = torch.linalg.svd(weight_i, full_matrices=False)
        _, _, next_right_vectors_transposed = torch.linalg.svd(
            weight_next,
            full_matrices=False,
        )
        next_right_vectors = next_right_vectors_transposed.T

        if left_vectors.shape[0] != next_right_vectors.shape[0]:
            raise ValueError(
                f"Layer {layer_index} dimensions do not match: "
                f"U_i={tuple(left_vectors.shape)}, "
                f"V_i+1={tuple(next_right_vectors.shape)}"
            )

        vector_count = min(left_vectors.shape[1], next_right_vectors.shape[1])
        cosine_values = torch.abs(
            torch.sum(
                left_vectors[:, :vector_count]
                * next_right_vectors[:, :vector_count],
                dim=0,
            )
        )
        means.append(float(cosine_values.mean()))
        standard_deviations.append(float(cosine_values.std(unbiased=False)))

    return means, standard_deviations


def fresh_initialization_statistics(seed):
    """Return alignment baselines for fresh balanced and Xavier networks."""
    statistics = {}
    for init_method in ("arora_balanced", "xavier"):
        network = Net(
            dim=3 * 32 * 32,
            num_classes=10,
            activation=torch.nn.Tanh(),
            hidden_layers=[1024, 512, 256, 128],
            seed=seed,
            init_method=init_method,
            arora_std=0.30,
            feedback_range=0.05,
        )
        weights = [
            layer.weight.detach().cpu().double()
            for layer in network.modules()
            if hasattr(layer, "weight") and layer.weight.ndim == 2
        ]
        statistics[init_method] = adjacent_singular_vector_statistics(weights)
    return statistics


def run_experiment(
    run_prefix,
    output_root="weight_dumps",
    conditions=("balanced", "xavier"),
    initialization_seed=4738,
):
    results = {}
    initialization_statistics = fresh_initialization_statistics(initialization_seed)

    for condition in conditions:
        run_name = f"{run_prefix}_{condition}"
        weights = load_forward_weights(run_name, output_root=output_root)
        statistics = adjacent_singular_vector_statistics(weights)
        results[condition] = statistics

        print(f"\n{condition}: {run_name}")
        means, standard_deviations = statistics
        for layer_index, statistic in enumerate(means, start=1):
            print(
                f"Layer {layer_index} -> {layer_index + 1}: "
                f"{statistic:.8f} +/- "
                f"{standard_deviations[layer_index - 1]:.8f}"
            )

    csv_path = os.path.join(
        output_root,
        f"singular_vector_alignment_{run_prefix}.csv",
    )

    fieldnames = [
        "balanced_init",
        "balanced_train",
        "xavier_init",
        "xavier_train",
    ]
    rows = []
    for layer_index in range(4):
        rows.append(
            {
                "balanced_init": (
                    f"{initialization_statistics['arora_balanced'][0][layer_index]:.8f} +/- "
                    f"{initialization_statistics['arora_balanced'][1][layer_index]:.8f}"
                ),
                "balanced_train": (
                    f"{results['balanced'][0][layer_index]:.8f} +/- "
                    f"{results['balanced'][1][layer_index]:.8f}"
                ),
                "xavier_init": (
                    f"{initialization_statistics['xavier'][0][layer_index]:.8f} +/- "
                    f"{initialization_statistics['xavier'][1][layer_index]:.8f}"
                ),
                "xavier_train": (
                    f"{results['xavier'][0][layer_index]:.8f} +/- "
                    f"{results['xavier'][1][layer_index]:.8f}"
                ),
            }
        )

    if os.path.exists(csv_path):
        os.remove(csv_path)
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved Experiment 3 statistics to {csv_path}")
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Measure adjacent-layer singular-vector alignment."
    )
    parser.add_argument(
        "run_prefix",
        help="Prefix used by Experiment 2, e.g. rfa_4738_B0.050_2",
    )
    parser.add_argument(
        "--output-root",
        default="weight_dumps",
        help="Directory containing the per-run Hickle folders.",
    )
    parser.add_argument(
        "--initialization-seed",
        type=int,
        default=4738,
        help="Seed for the fresh balanced and Xavier initialization baselines.",
    )
    args = parser.parse_args()
    run_experiment(
        args.run_prefix,
        output_root=args.output_root,
        initialization_seed=args.initialization_seed,
    )


if __name__ == "__main__":
    main()
