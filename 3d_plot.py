"""
3D surface plot of word usage distribution over training epochs.
Shows how each method distributes its generated valid words.
"""

import os
import itertools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


global_root = os.getcwd()


def read_log_file(file_path):
    with open(file_path, 'r') as file:
        steps = []
        current_step = {}
        for line in file:
            line = line.strip()
            if line == "-----":
                if current_step:
                    steps.append(current_step)
                current_step = {}
            else:
                key, value = line.split(":")
                current_step[key] = float(value)
        if current_step:
            steps.append(current_step)
        return steps


def extract_and_sort_values(steps, keys_of_interest):
    sorted_values_per_step = []
    accum_step = {key: 0.0 for key in keys_of_interest}
    for i, step in enumerate(steps):
        for key in keys_of_interest:
            if key in step:
                accum_step[key] += step[key]
        if (i + 1) % 10 == 0:
            values = [accum_step[key] for key in keys_of_interest]
            values.sort(key=lambda x: -x)
            sorted_values_per_step.append(values)
            accum_step = {key: 0.0 for key in keys_of_interest}
    return sorted_values_per_step


keys_of_interest = [''.join(p) for p in itertools.permutations('0123')]

fig, axs = plt.subplots(2, 2, figsize=(6, 6.6), subplot_kw={'projection': '3d'})

root = global_root + '/saved/'
path_title = [
    (root + 'Scrambler-NBP-0.log', 'NBP'),
    (root + 'Scrambler-CMM8-0.log', 'CMM-8'),
    (root + 'Scrambler-EDE-0.log', 'EDE'),
    (root + 'Scrambler-REFLECT-0.log', 'IAS'),
]

norm = Normalize(vmin=0, vmax=1)

for ax, (path, title) in zip(axs.ravel(), path_title):
    steps = read_log_file(path)
    sorted_values_per_step = extract_and_sort_values(steps, keys_of_interest)

    X, Y = np.meshgrid(
        range(len(sorted_values_per_step[0])),
        range(len(sorted_values_per_step)))
    Z = np.array(sorted_values_per_step)
    Y *= 10
    Z /= 10

    surf = ax.plot_surface(X, Y, Z, cmap='viridis', norm=norm, shade=True)
    ax.set_zlim(0, 1.5)
    ax.set_xlabel('Legal words')
    ax.set_ylabel('Epoch')
    ax.set_zlabel('Average usage')
    ax.set_title(title)

fig.subplots_adjust(left=0.01, right=0.90, bottom=0.01, top=0.99,
                    wspace=0.13, hspace=0.0)
plt.show()
