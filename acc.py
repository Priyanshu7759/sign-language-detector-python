import pickle
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
with open('data.pickle', 'rb') as f:
    data_dict = pickle.load(f)

X = data_dict['data']
y = data_dict['labels']

# Split
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize models
models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    
  "SVM (RBF)": SVC(kernel='rbf', C=1, gamma='scale'),  "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# Train and evaluate
results = {}
for name, model in models.items():
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name} Accuracy: {acc*100:.2f}%")

# Find best model
best_model = max(results, key=results.get)
print(f"\n✅ Best Model: {best_model} with accuracy {results[best_model]*100:.2f}%")

# Save best model
final_model = models[best_model]
with open('model.p', 'wb') as f:
    pickle.dump({'model': final_model}, f)