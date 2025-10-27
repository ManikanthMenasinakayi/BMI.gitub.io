import matplotlib.pyplot as plt 
import pandas as pd  
import numpy as np
import os
os.chdir("C:\\Users\\Manikanth\\OneDrive\Desktop\\Artificial inteligence\\Machine Learning\\Projects\\BMI-KNN Method")
df=pd.read_csv(r"C:\Users\Manikanth\OneDrive\Desktop\Artificial inteligence\Machine Learning\Projects\BMI-KNN Method\BMI_raw.csv")

#the following method is used when there is kg and cm unit is there with its values to encode the data
# df['Weight(x2)']=df['Weight(x2)'].apply(lambda a:a.replace("kg","")).astype('int')
# df['Height(y2)']=df['height(y2)'].apply(lambda a:a.replace("cm","")).astype('int')

#to remove any duplicated value (Data Preprocessing)
df=df.drop_duplicates()
# print(df.duplicated().sum())
# print(df.isnull().sum())

#Divide data into input and output
x=df.iloc[:,[0,1]].values #input:Height and weight which is all rows and 0th and 1st colum
y=df.iloc[:,2].values #output:class which is all rows and 2nd column

#import classifiers/Regressor clusterer. Create an object of the imported module
from sklearn.neighbors import KNeighborsClassifier #This is classifier
k=19 #k>1,k!=even, k is near to sq.root of total number of data points(in this case there are 400 data points so sqrt(400)=20)
model=KNeighborsClassifier(n_neighbors=k,metric='euclidean')

#fit the model
model.fit(x,y)

#predict the output
# Ensure the order of features matches the training data: [Height, Weight]
# predicted=model.predict([[191,54]])
# print(predicted)

#Evaluation metrics for classification
# -Accuracy Score 
# -Confusion Matrix
# -Classification Report
# -Precision Score
# -Recall score 
# -F1 Score 
# -AUC ROC Curve
y_pred=model.predict(x) #Predicted value
# print(y_pred) #Predicted value
# print(y) #Actual value

#For Accuracy score:
from  sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
accu_scr=accuracy_score(y,y_pred)
# Tips to increase accuracy:
# 1. Tune the value of k (try different values and choose the best).
# 2. Scale your features (StandardScaler or MinMaxScaler).
# 3. Try different distance metrics (e.g., 'manhattan').
# 4. Remove outliers or clean data further.
# 5. Use cross-validation to select the best parameters.
# print(accu_scr) #0.8671875

#For Confusion Matrix Classification Report
from sklearn.metrics import confusion_matrix,classification_report
conf_matrx=confusion_matrix(y,y_pred)
conf_matrx = pd.DataFrame(
    confusion_matrix(y, y_pred),
    index=model.classes_,
    columns=model.classes_
)
# print(conf_matrx)
cls_report=classification_report(y,y_pred)
# print(cls_report)

#Data visualization

df1=df[df['Class']=='Extremely Weak']
df2=df[df['Class']=='Weak']
df3=df[df['Class']=='Normal']
df4=df[df['Class']=='Overweight']
df5=df[df['Class']=='Obesity']
df6=df[df['Class']=='Extreme Obesity']
plt.figure(figsize=(15,5))
plt.scatter(df1['Weight(x2)'], df1['Height(y2)'],label='Extremely Weak',marker='*')
plt.scatter(df2['Weight(x2)'], df2['Height(y2)'],label='Weak',marker='*')
plt.scatter(df3['Weight(x2)'], df3['Height(y2)'],label='Normal',marker='*')
plt.scatter(df4['Weight(x2)'], df4['Height(y2)'],label='Overweight',marker='*')
plt.scatter(df5['Weight(x2)'], df5['Height(y2)'],label='Obesity',marker='*')
plt.scatter(df6['Weight(x2)'], df6['Height(y2)'],label='Extreme Obesity',marker='*')
plt.xticks(np.arange(45,165,5),rotation=40)
plt.yticks(np.arange(138,210,5))
plt.grid()
plt.xlabel("Weight(in kg)")
plt.ylabel("Height(in cm)")
plt.title("BMI Classifier using KNN")
plt.legend()
# plt.show()

#Deployment
import joblib
joblib.dump(model,"knn_model") #to export the model as knn model

import streamlit as st 
st.header("BMI Classification based on height and weight")
st.subheader("This ML model is accomplished by using KNN Classifier Algorithm")
weight=st.number_input("Enter the weight(in kg)",min_value=40,max_value=100,value=65,step=1)
height=st.number_input("Enter the height(in cm)",min_value=140,max_value=195,value=160,step=1)

if st.button("PREDICT"):
    op=model.predict([[height,weight]])
    st.subheader("The person having weight "+str(weight)+"kg and height "+str(height)+"cm is categorized as "+str(op[0])+".")

# to run write this in terminal
# python -m streamlit run KNN.py