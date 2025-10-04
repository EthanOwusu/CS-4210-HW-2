#-------------------------------------------------------------------------
# AUTHOR: Ethan Owusu-Bour
# FILENAME: naive_bayes.py
# SPECIFICATION: description of the program
# FOR: CS 4210- Assignment #2
# TIME SPENT: about 60  minutes
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.naive_bayes import GaussianNB
import pandas as pd

dbTraining = []
dbTest = []

#Reading the training data using Pandas
df = pd.read_csv('weather_training.csv')
for _, row in df.iterrows():
    dbTraining.append(row.tolist())

#Transform the original training features to numbers and add them to the 4D array X.
#For instance Sunny = 1, Overcast = 2, Rain = 3, X = [[3, 1, 1, 2], [1, 3, 2, 2], ...]]
#--> add your Python code here
X = []
Outlook = {"Sunny":1, "Overcast": 2, "Rain":3}
Temperature = {"Cool":1, "Mild" : 2, "Hot" : 3}
Humidity = {"Normal":1, "High" : 2}
Wind = {"Weak":1, "Strong" : 2}
for row in dbTraining:
    X.append([Outlook[row[1]], Temperature[row[2]], Humidity[row[3]], Wind[row[4]]])

#Transform the original training classes to numbers and add them to the vector Y.
#For instance Yes = 1, No = 2, so Y = [1, 1, 2, 2, ...]
#--> add your Python code here
Y = []
Class = {"Yes":1,"No":2}
for row in dbTraining:
    Y.append(Class[row[5]])

#Fitting the naive bayes to the data using smoothing
#--> add your Python code here
clf = GaussianNB()
clf.fit(X, Y)

#Reading the test data using Pandas
df = pd.read_csv('weather_test.csv')
for _, row in df.iterrows():
    dbTest.append(row.tolist())

#Printing the header of the solution
#--> add your Python code here
print(f"{'Day':<8}{'Outlook':<12}{'Temperature':<12}{'Humidity':<10}{'Wind':<10}{'Play Tennis':<12}{'Confidence':<10}")

#Use your test samples to make probabilistic predictions. For instance: clf.predict_proba([[3, 1, 2, 1]])[0]
#--> add your Python code here
reversed_class = {v:k for k, v in Class.items()}
for row in dbTest:
    X_test = [[Outlook[row[1]], Temperature[row[2]], Humidity[row[3]], Wind[row[4]]]]
    predicted_class = clf.predict(X_test)[0]
    pred_class = reversed_class[predicted_class]
    probability = clf.predict_proba(X_test)[0]
    print(f"{row[0]:<8}{row[1]:<12}{row[2]:<12}{row[3]:<10}{row[4]:<10}{pred_class:<12}{probability[predicted_class-1]:.2f}")
