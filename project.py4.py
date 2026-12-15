import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import pandas as pd

# Small dataset
data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8],
    "marks": [35, 40, 50, 55, 65, 70, 80, 85]
}
df = pd.DataFrame(data)

X = df[["study_hours"]]  # 2D-a vaikanum, ithu thaan mukkiyam
y = df["marks"]

model = LinearRegression()
model.fit(X, y)

# Graph
plt.scatter(X, y, label="Actual observations")
plt.plot(X, model.predict(X), label="Regression line")
plt.xlabel("Study Hours")
plt.ylabel("Exam Marks")
plt.title("Student Marks Prediction")
plt.legend()
plt.show()
