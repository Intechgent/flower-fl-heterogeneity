"""pytorchexample: A Flower / PyTorch app."""

import torch
import json
import time
from datetime import datetime
from pathlib import Path
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from pytorchexample.task import NUM_CLASSES, Net, load_centralized_dataset, test, set_seed

# Create ServerApp
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""
    set_seed(context.run_config["seed"])

    # Read run config
    fraction_evaluate: float = context.run_config["fraction-evaluate"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["learning-rate"]

    # Load global model
    dataset = context.run_config["dataset"]
    global_model = Net(NUM_CLASSES[dataset])
    arrays = ArrayRecord(global_model.state_dict())

    # Initialize FedAvg strategy
    strategy = FedAvg(fraction_evaluate=fraction_evaluate,
                      min_train_nodes=1, min_evaluate_nodes=1, min_available_nodes=1)
    num_clients = len(list(grid.get_node_ids()))
    start = time.time()

    # Start strategy, run FedAvg for `num_rounds`
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=lambda rnd, arrays: global_evaluate(rnd, arrays, dataset),
    )
    save_results(context, result, num_clients, time.time() - start)

    if context.run_config["save-model"]:
        # Save final model to disk
        print("\nSaving final model to disk...")
        state_dict = result.arrays.to_torch_state_dict()
        torch.save(state_dict, "final_model.pt")


def global_evaluate(server_round: int, arrays: ArrayRecord, dataset: str) -> MetricRecord:
    """Evaluate model on central data."""

    # Load the model and initialize it with the received weights
    model = Net(NUM_CLASSES[dataset])
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load entire test set
    test_dataloader = load_centralized_dataset(dataset)

    # Evaluate the global model on the test set
    test_loss, test_acc = test(model, test_dataloader, device)

    # Return the evaluation metrics
    return MetricRecord({"accuracy": test_acc, "loss": test_loss})


def save_results(context, result, num_clients, train_time):
    """Write per-round metrics, settings, commit and timing to a JSON file."""
    cfg = dict(context.run_config)
    name = (f"{cfg['dataset']}_{cfg['partitioner']}_a{cfg['alpha']}_e{cfg['local-epochs']}"
            f"_lr{cfg['learning-rate']}_n{num_clients}_s{cfg['seed']}")
    train = result.train_metrics_clientapp    
    rounds = []
    for rnd, rec in sorted(result.evaluate_metrics_serverapp.items()):
        row = {"round": rnd, "accuracy": float(rec["accuracy"]), "loss": float(rec["loss"])}
        if rnd in train:
            row["train_loss"] = float(train[rnd]["train_loss"])
        rounds.append(row)
    out = {
        "name": name,
        "config": cfg,
        "num_clients": num_clients,
        "train_time_s": round(train_time, 1),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "rounds": rounds,
    }
    folder = Path.home() / "fl-heterogeneity-results"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"\nSaved results to {path}\n")
