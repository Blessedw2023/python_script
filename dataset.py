
 Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# %matplotlib inline   # Uncomment if running in Jupyter Notebook



# Load iris dataset from sklearn
iris = load_iris(as_frame=True)
df = iris.frame  # Convert to Pandas DataFrame
df['species'] = iris.target_names[iris.target]  # Add species column

print("✅ Iris dataset loaded successfully!")

# Display the first few rows
print("\n🔹 First 5 rows of the dataset:")
print(df.head())

# Check dataset structure
print("\n🔹 Dataset Info:")
print(df.info())

# Check missing values
print("\n🔹 Missing Values:")
print(df.isnull().sum())



# Descriptive statistics
print("\n🔹 Descriptive Statistics:")
print(df.describe())

# Group by species and compute mean
print("\n🔹 Mean values per species:")
print(df.groupby("species").mean())



# Set Seaborn style
sns.set(style="whitegrid")

# Line Chart (simulated trend with index vs sepal length)
df["sepal length (cm)"].plot(kind="line", title="Sepal Length Trend")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.show()

# Bar Chart (average petal length per species)
df.groupby("species")["petal length (cm)"].mean().plot(kind="bar", color="skyblue")
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# Histogram (distribution of sepal length)
df["sepal length (cm)"].plot(kind="hist", bins=20, color="orange", edgecolor="black")
plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# Scatter Plot (sepal length vs petal length)
plt.scatter(df["sepal length (cm)"], df["petal length (cm)"], alpha=0.7, c=df['species'].astype('category').cat.codes)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.show()



print("\n Findings:")
print("- The dataset contains {} rows and {} columns.".format(df.shape[0], df.shape[1]))
print("- Each flower sample belongs to one of three species: Setosa, Versicolor, Virginica.")
print("- Summary statistics show Virginica tends to have larger petal and sepal measurements.")
print("- The bar chart shows Setosa has the smallest average petal length, Virginica the largest.")
print("- The scatter plot reveals clear separation of Setosa from the other two species by petal length.")
