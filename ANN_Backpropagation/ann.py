import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load dataset
data = pd.read_csv("student.csv")

print("Dataset:")
print(data)

# Features and Target
X = data[['Hours']]
y = data['Pass']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature Scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Build ANN Model
model = Sequential()

# Hidden Layer
model.add(Dense(units=4,
                activation='relu',
                input_shape=(1,)))

# Output Layer
model.add(Dense(units=1,
                activation='sigmoid'))

# Compile Model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train Model
model.fit(
    X_train,
    y_train,
    epochs=100,
    verbose=1
)

# Evaluate Model
loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nAccuracy =", round(accuracy * 100, 2), "%")

# New Sample for Prediction
hours = pd.DataFrame([[6]], columns=["Hours"])

# Scale the input
hours_scaled = sc.transform(hours)

# Predict
prediction = model.predict(hours_scaled)

print("\nPrediction Value:", prediction[0][0])

if prediction[0][0] > 0.5:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")
