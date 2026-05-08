import pandas as pd
import numpy as np
from math import log2

data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast', 'Sunny', 'Sunny', 'Rain', 'Sunny',
                'Overcast', 'Overcast', 'Rain'],
    'Temperature': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 'Cool', 'Mild', 'Cool', 'Mild', 'Mild', 'Mild', 'Hot',
                    'Mild'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'Normal', 'Normal',
                 'High', 'Normal', 'High'],
    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong',
             'Weak', 'Strong'],
    'PlayTennis': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}

df = pd.DataFrame(data)

def entropy(target_col):
    values, counts = np.unique(target_col, return_counts=True)
    entropy_value = 0

    for i in range(len(values)):
        p = counts[i] / np.sum(counts)
        entropy_value -= p * log2(p)

    return entropy_value

def information_gain(data, feature, target="PlayTennis"):
    total_entropy = entropy(data[target])

    values, counts = np.unique(data[feature], return_counts=True)
    weighted_entropy = 0

    for i in range(len(values)):
        subset = data[data[feature] == values[i]]
        weight = counts[i] / np.sum(counts)
        weighted_entropy += weight * entropy(subset[target])

    info_gain = total_entropy - weighted_entropy
    return info_gain

print("Total Entropy:", entropy(df['PlayTennis']))
print("\nInformation Gain for each feature:\n")

features = ['Outlook', 'Temperature', 'Humidity', 'Wind']

for feature in features:
    ig = information_gain(df, feature)
    print(f"{feature}: {ig:.4f}")

 # Total
    # Entropy: 0.9402859586706311

    # Information Gain for each feature:
    # Outlook: 0.2467
    # Temperature: 0.0292
    # Humidity: 0.1518
    # Wind: 0.0481
