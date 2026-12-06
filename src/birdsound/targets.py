import numpy as np


def make_targets(records, labels):
    label_to_index = {label: index for index, label in enumerate(labels)}
    targets = np.zeros((len(records), len(labels)), dtype=np.float32)
    for row_index, row in enumerate(records.itertuples()):
        for label in {row.primary_label, *row.secondary_labels}:
            targets[row_index, label_to_index[label]] = 1.0
    return targets
