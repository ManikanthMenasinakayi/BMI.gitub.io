import matplotlib.pyplot as plt 
import pandas as pd  
df=pd.read_csv(r"C:\Users\Manikanth\OneDrive\Desktop\Artificial inteligence\Machine Learning\BMI-Classification example\bmi.csv")
plt.scatter(df.Weight,df.Height)
plt.show()