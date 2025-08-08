import os
import numpy as np
import pandas as pd
from collections import defaultdict
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def tabulate_events(dpath):
    summary_iterators = [EventAccumulator(os.path.join(dpath, dname)).Reload() for dname in os.listdir(dpath) if dname.startswith('events')]
    assert len(summary_iterators) == 1
    tags = set(*[si.Tags()['scalars'] for si in summary_iterators])
    
    out = defaultdict(list)
    steps = []

    for tag in tags:
        steps = [e.step for e in summary_iterators[0].Scalars(tag)]
        for events in zip(*[acc.Scalars(tag) for acc in summary_iterators]):
            assert len(set(e.step for e in events)) == 1
            out[tag].append([e.value for e in events])
    return out, steps

def to_csv(dpath):
    dirs = os.listdir(dpath)

    d, steps = tabulate_events(dpath)
    tags, values = zip(*d.items())
    np_values = np.array(values)
    df = pd.DataFrame(dict((f"{tags[i]}", np_values[i][:, 0]) for i in range(np_values.shape[0])), index=steps, columns=tags)
    df.to_csv(os.path.join(dpath, "logger.csv"))

def read_event(path):
    to_csv(path)
    return pd.read_csv(os.path.join(path, "logger.csv"), index_col=0)

def empty_dir(folder):
    if os.path.exists(folder):
        for filename in os.listdir(folder):
            file_path = os.path.join(folder, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print('Failed to delete %s. Reason: %s' % (file_path, e))



def log_run_results_to_file(
    output_path,
    dataset_name,
    split_type,
    val_losses,
    accs,
    durations,
    str_optimizer,
    str_preconditioner,
    lr,
    weight_decay,
    epochs,
    runs,
    early_stopping,
    momentum=None,
    eps=None,
    update_freq=None,
    gamma=None,
    alpha=None,
    hyperparam=None
):
    from statistics import mean, stdev

    def format_value(val):
        return f"{val:.4f}" if isinstance(val, float) else str(val)

    # Aggregate stats
    mean_val_loss = mean(val_losses)
    mean_acc = 100 * mean(accs)
    std_acc = 100 * stdev(accs) if len(accs) > 1 else 0.0
    mean_time = mean(durations)

    # New header order (metrics first)
    headers = [
        "Test Acc (%)", "± Std", "Val Loss", "Time (s)",
        "Dataset", "Split", "Runs", "Epochs", "Optimizer", "Preconditioner", "LR", "Weight Decay",
        "Early Stop", "Momentum", "Eps", "Update Freq", "Gamma", "Alpha", "Hyperparam"
    ]
    values = [
        f"{mean_acc:.2f}", f"{std_acc:.2f}", f"{mean_val_loss:.4f}", f"{mean_time:.3f}",
        dataset_name, split_type, runs, epochs, str_optimizer, str_preconditioner, format_value(lr), format_value(weight_decay),
        early_stopping, format_value(momentum), format_value(eps), format_value(update_freq), format_value(gamma),
        format_value(alpha), str(hyperparam)
    ]

    # Format markdown table

    if not os.path.exists(os.path.exists(output_path)):
        table = "| " + " | ".join(headers) + " |\n"
        table += "| " + " | ".join(["---"] * len(headers)) + " |\n"
        table += "| " + " | ".join(map(str, values)) + " |\n"
        mode = "w"
    else:
        table = "| " + " | ".join(map(str, values)) + " |\n"

        mode = "a"

    with open(output_path, mode) as f:
        f.write(table )

    print(f"✅ Results written to: {output_path}")

