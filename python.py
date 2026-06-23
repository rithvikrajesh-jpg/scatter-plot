import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


# load dataset
HouseDF = pd.read_csv("USA_Housing.csv")

# Display first few rows
print(HouseDF.head())

# Display dataset information
HouseDF.info()

# Display columns names
print(HouseDF.columns)

# select numeric columns only (drop non-numeric like Address)
numeric_cols = HouseDF.select_dtypes(include=[np.number])

# For pairplot, sample rows to avoid creating an excessively large figure
sample_n = min(1000, len(numeric_cols))
sample_df = numeric_cols.sample(n=sample_n, random_state=42)

sns.pairplot(sample_df)
plt.suptitle("Pairplot (sample)", y=1.02)
plt.show()

# create heatmap of correlations
plt.figure(figsize=(10, 8))
sns.heatmap(numeric_cols.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()