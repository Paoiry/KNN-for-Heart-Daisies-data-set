import kaggle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
kaggle.api.authenticate()
kaggle.api.dataset_download_files('tan5577/heart-failure-dataset',path='.', unzip=True)

df = pd.read_csv('heart.csv')
df = pd.get_dummies(df,columns=["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"], drop_first= True)

x = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']
n = input('n: ')

xtrain, xtest, ytrain, ytest = train_test_split(x, y, train_size=0.6, test_size=0.4,shuffle=True, random_state=42)
model = KNeighborsClassifier(int(n))
model.fit(xtrain,ytrain)
result = model.predict(xtest)
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
print("Accuracy:", accuracy_score(ytest, result))
print("\nConfusion Matrix:\n", confusion_matrix(ytest, result))
print("\nClassification Report:\n", classification_report(ytest, result))
