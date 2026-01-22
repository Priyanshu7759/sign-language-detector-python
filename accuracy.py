import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# --- 1. Define Your Class Labels ---
# This dictionary maps the class index (0-35) to the character
labels_dict = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J',
    10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R', 18: 'S', 19: 'T',
    20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y', 25: 'Z',
    26: '0', 27: '1', 28: '2', 29: '3', 30: '4', 31: '5', 32: '6', 33: '7', 34: '8', 35: '9'
}

# --- 2. Load Data and Model ---
try:
    data_dict = pickle.load(open('./data.pickle', 'rb'))
    data = np.asarray(data_dict['data'])
    labels = np.asarray(data_dict['labels'])
except FileNotFoundError:
    print("Error: 'data.pickle' not found. Please run create_dataset.py first.")
    exit()

try:
    model_dict = pickle.load(open('./model.p', 'rb'))
    model = model_dict['model']
except FileNotFoundError:
    print("Error: 'model.p' not found. Please run train_classifier.py first.")
    exit()

# --- 3. Create Test Set ---
# Use the same split as the training script
x_train, x_test, y_train, y_test = train_test_split(
    data, 
    labels, 
    test_size=0.2, 
    shuffle=True, 
    stratify=labels,
    random_state=42  # Use a fixed state for reproducible results
)

# --- 4. Make Predictions ---
y_predict = model.predict(x_test)

# --- 5. Calculate and Print Overall Accuracy ---
overall_score = accuracy_score(y_predict, y_test)
print('=======================================================')
print(f'OVERALL MODEL ACCURACY: {overall_score * 100:.2f}%')
print('=======================================================')

# --- 6. Calculate and Print Per-Class Accuracy ---
cm = confusion_matrix(y_test, y_predict)

print("\n--- ACCURACY PER CHARACTER ---")
# The diagonal of the confusion matrix contains the correct predictions for each class
per_class_accuracy = cm.diagonal() / cm.sum(axis=1)

for i in range(len(per_class_accuracy)):
    class_label = labels_dict.get(i, f"Class {i}") # Get 'A', 'B', etc.
    accuracy = per_class_accuracy[i] * 100
    total_samples = cm.sum(axis=1)[i]
    
    print(f"Accuracy for '{class_label}': {accuracy:.2f}% \t ({cm[i, i]}/{total_samples} correct)")
    
print('-------------------------------------------------------\n')

# --- 7. Generate and Show Confusion Matrix Graph ---
# Create string labels for the graph (e.g., 'A', 'B', 'C'...)
graph_labels = [labels_dict.get(i, str(i)) for i in range(len(per_class_accuracy))]

plt.figure(figsize=(15, 12)) # Make figure larger
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=graph_labels, 
            yticklabels=graph_labels)

plt.title('Confusion Matrix (Accuracy Graph)')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

print("Graph window opened. Close the graph window to exit.")