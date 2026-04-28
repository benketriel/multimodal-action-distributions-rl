"""
Experiment viewer: plots overall return and adversary return curves.
Reads log files for all methods and plots mean across 3 seeds.
"""

import os
import itertools
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines


global_root = os.getcwd()


def iterative_sum(x, n):
    total = 0
    for k in range(n):
        total += 1 / (x - k)
    return total


def log_to_df(root, file_paths, keys, smooth_factor):
    """Convert log files to DataFrame and apply smoothing."""
    dfs = []
    for file_path in file_paths:
        with open(os.path.join(root, file_path), 'r') as f:
            lines = f.readlines()

        data = []
        curr_iteration = 0
        value_sum = 0
        for line in lines:
            line = line.strip()
            if line == "-----":
                curr_iteration += 1
                if curr_iteration > 1:
                    data.append({'iteration': curr_iteration,
                                 'value': value_sum})
                value_sum = 0
            else:
                for key in keys:
                    if line.startswith(key):
                        value = float(line.split(':')[1])
                        value_sum += value

        df = pd.DataFrame(data)
        df['value'] = df['value'].rolling(window=smooth_factor).mean()
        df['iteration'] = df['iteration'].rolling(
            window=smooth_factor).mean()
        dfs.append(df)

    df = pd.concat(dfs)
    df = df.groupby('iteration').mean().reset_index()
    return df.dropna()


def plot_logs(root, experiment_dict, key, sub_keys, title,
              x_label, y_label, smooth_factor, hlines_list):
    """Plot logs."""
    plt.figure(figsize=(7, 5))

    line_styles = ['-', '--', '-.', ':']
    markers = ['o', 'v', '^', '<', '>', 's', 'p', '*', 'h']
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'purple', 'orange']

    line_style_cycle = itertools.cycle(line_styles)
    marker_cycle = itertools.cycle(markers)
    color_cycle = itertools.cycle(colors)

    marker_interval = 100
    legend_elements = []

    for experiment, filenames in experiment_dict.items():
        try:
            df_sub = log_to_df(root, filenames, sub_keys, smooth_factor)
            df_all = log_to_df(root, filenames, [key], smooth_factor)

            line_style = next(line_style_cycle)
            marker = next(marker_cycle)
            color = next(color_cycle)

            if any(sub_keys):
                plt.plot(df_sub['iteration'], df_sub['value'],
                         linestyle=line_style, color=color, alpha=0.3)
                marked_data = df_sub.iloc[::marker_interval, :]
                plt.scatter(marked_data['iteration'],
                            marked_data['value'],
                            marker=marker, color=color, alpha=0.3)

            plt.plot(df_all['iteration'], df_all['value'],
                     linestyle=line_style, color=color, label=experiment)
            marked_data = df_all.iloc[::marker_interval, :]
            plt.scatter(marked_data['iteration'], marked_data['value'],
                        marker=marker, color=color)

            legend_elements.append(mlines.Line2D(
                [], [], color=color, marker=marker,
                linestyle=line_style, label=experiment))
        except Exception as e:
            print(e)

    for hline in hlines_list:
        plt.axhline(y=hline['value'], linestyle='--', color='gray')
        plt.text(x=hline['position'], y=hline['value'],
                 s=hline['name'] + ' ', va='bottom', ha='left',
                 transform=plt.gca().get_yaxis_transform(), color='gray')

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.legend(framealpha=1, handles=legend_elements)
    plt.tight_layout()
    plt.show()


def get_last_epoch_value(root, filenames, key, smooth_factor):
    """Extract the value for the last epoch in each log file."""
    last_epoch_values = []
    for file_path in filenames:
        try:
            df = log_to_df(root, [file_path], [key], smooth_factor)
            last_value = df.iloc[-1]['value']
            last_epoch_values.append(last_value)
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
    return last_epoch_values


# --- Configuration ---

root = global_root + '/saved/'
experiment_dict = {
    'CARTESIAN': ['JOINT-0.log', 'JOINT-1.log', 'JOINT-2.log'],
    'IAS':       ['REFLECT-0.log', 'REFLECT-1.log', 'REFLECT-2.log'],
    'EDE':       ['EDE-0.log', 'EDE-1.log', 'EDE-2.log'],
    'CMM-2':     ['CMM2-0.log', 'CMM2-1.log', 'CMM2-2.log'],
    'CMM-8':     ['CMM8-0.log', 'CMM8-1.log', 'CMM8-2.log'],
    'UNIMODAL':  ['IND-0.log', 'IND-1.log', 'IND-2.log'],
    'NBP':       ['NBP-0.log', 'NBP-1.log', 'NBP-2.log'],
}

key = 'return'
sub_keys = []
title = 'Overall Return'
x_label = 'Epoch'
y_label = 'Return'
smooth_factor = 100

words_n = 4
episode_len = 10
expected_random_legal = (
    (episode_len / 3)
    + math.factorial(words_n)
    * (1 - (1 - 1 / math.factorial(words_n)) ** episode_len)
    * (1 / 3 + 1 / 3 * (1 - 1 / math.factorial(words_n))))
print(f"Expected random legal: {expected_random_legal:.2f}")

hlines_list = [
    {'name': 'Valid words', 'value': 10 / 3, 'position': 0.5},
    {'name': 'Different words', 'value': 20 / 3, 'position': 0},
    {'name': 'Random valid words', 'value': expected_random_legal,
     'position': 0},
]

# Plot overall return
plot_logs(root, experiment_dict, key, sub_keys, title,
          x_label, y_label, smooth_factor, hlines_list)

# Plot adversary return (unpredictability)
key = 'non_predictable_word'
hlines_list = []
title = 'Adversary Return'
y_label = 'Return'
sub_keys = []

plot_logs(root, experiment_dict, key, sub_keys, title,
          x_label, y_label, smooth_factor, hlines_list)

# Print variance for the last epoch
for experiment, filenames in experiment_dict.items():
    last_vals = get_last_epoch_value(
        root, filenames, key, smooth_factor)
    variance = np.var(last_vals)
    print(f"{experiment}: {variance:.3f}")
