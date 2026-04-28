"""
Word plotter: shows the average usage of each valid word across training.
Plots the sorted word frequency for each method, averaged over 3 seeds.
"""

import os
import itertools

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines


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
    smoothening = 100
    for i, step in enumerate(steps):
        for key in keys_of_interest:
            if key in step:
                accum_step[key] += step[key]
        if (i + 1) % smoothening == 0:
            values = [accum_step[key] / smoothening
                      for key in keys_of_interest]
            values.sort(key=lambda x: -x)
            sorted_values_per_step.append(values)
            accum_step = {key: 0.0 for key in keys_of_interest}
    return sorted_values_per_step


def pad_list(list_of_lists):
    max_length = max(len(l) for l in list_of_lists)
    return [l + [[0.] * len(l[0])] * (max_length - len(l))
            for l in list_of_lists]


def plot_graph(sorted_values_per_step, experiment_name, color,
               linestyle, marker):
    data = np.array(sorted_values_per_step)
    avg = np.mean(data, axis=1)
    x = np.arange(len(avg)) * 100

    plt.plot(x, avg, label=experiment_name, color=color,
             linestyle=linestyle)
    plt.scatter(x, avg, color=color, marker=marker)


keys_of_interest = [''.join(p) for p in itertools.permutations('0123')]
root = global_root + '/saved/'
experiment_dict = {
    'CARTESIAN': ['Scrambler-JOINT-0.log', 'Scrambler-JOINT-1.log',
                  'Scrambler-JOINT-2.log'],
    'IAS':       ['Scrambler-REFLECT-0.log', 'Scrambler-REFLECT-1.log',
                  'Scrambler-REFLECT-2.log'],
    'EDE':       ['Scrambler-EDE-0.log', 'Scrambler-EDE-1.log',
                  'Scrambler-EDE-2.log'],
    'CMM-2':     ['Scrambler-CMM2-0.log', 'Scrambler-CMM2-1.log',
                  'Scrambler-CMM2-2.log'],
    'CMM-8':     ['Scrambler-CMM8-0.log', 'Scrambler-CMM8-1.log',
                  'Scrambler-CMM8-2.log'],
    'UNIMODAL':  ['Scrambler-IND-0.log', 'Scrambler-IND-1.log',
                  'Scrambler-IND-2.log'],
    'NBP':       ['Scrambler-NBP-0.log', 'Scrambler-NBP-1.log',
                  'Scrambler-NBP-2.log'],
}

hline_value = 10 / 24
hline_name = 'Only legal words'

colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'purple', 'orange']
line_styles = ['-', '--', '-.', ':']
markers = ['o', 'v', '^', '<', '>', 's', 'p', '*', 'h']

color_cycle = itertools.cycle(colors)
line_style_cycle = itertools.cycle(line_styles)
marker_cycle = itertools.cycle(markers)

plt.figure(figsize=(7, 5))
plt.title('Legal word usage')
legend_elements = []

for experiment_label, file_names in experiment_dict.items():
    color = next(color_cycle)
    linestyle = next(line_style_cycle)
    marker = next(marker_cycle)

    all_values = []
    for file_name in file_names:
        file_path = os.path.join(root, file_name)
        steps = read_log_file(file_path)
        sorted_values = extract_and_sort_values(steps, keys_of_interest)
        all_values.append(sorted_values)

    all_values = pad_list(all_values)
    avg_values = np.mean(all_values, axis=0)
    plot_graph(avg_values, experiment_label, color, linestyle, marker)

    legend_elements.append(mlines.Line2D(
        [], [], color=color, marker=marker,
        linestyle=linestyle, label=experiment_label))

plt.axhline(y=hline_value, linestyle='--', color='gray')
plt.text(x=1.0, y=hline_value, s=hline_name + ' ',
         va='bottom', ha='right',
         transform=plt.gca().get_yaxis_transform(), color='gray')

plt.xlabel('Epoch')
plt.ylabel('Average word usage')
plt.legend(handles=legend_elements)
plt.tight_layout()
plt.show()

# Print variance for the last epoch
print("\nVariance for the last epoch:")
for experiment_label, file_names in experiment_dict.items():
    all_values = []
    for file_name in file_names:
        file_path = os.path.join(root, file_name)
        steps = read_log_file(file_path)
        sorted_values = extract_and_sort_values(steps, keys_of_interest)
        all_values.append(sorted_values)

    all_values = pad_list(all_values)
    last_values = [run[-1] for run in all_values]
    last_values = np.mean(last_values, axis=1)
    variance = np.var(last_values)
    print(f"{experiment_label}: {variance:.3f}")
