import pandas as pd
import matplotlib.pyplot as plt
from pandas.plotting import parallel_coordinates

# Load dataset
df = pd.read_csv("diabetes.csv")

# ----- Removed Invalid Zero Values ---- Checked and pre-viewed the data -----

cols_with_invalid_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

df_clean = df.copy()

for col in cols_with_invalid_zero:
    df_clean = df_clean[df_clean[col] != 0]

print("\nDataset shape comparison:")
print("Original shape:", df.shape)
print("Cleaned shape:", df_clean.shape)
df = df_clean

counts = df["Outcome"].value_counts().sort_index()
# --------- Univariate ---------
# Bar plot
plt.figure()
plt.bar(["No Diabetes (0)", "Diabetes (1)"], counts.values)

plt.title("Distribution of Diabetes Outcome")
plt.ylabel("Count")
plt.xlabel("Class")
plt.show()

#histoghram
plt.figure()
plt.hist(df["BMI"], bins=30)
plt.title("Distribution of BMI")
plt.xlabel("BMI")
plt.ylabel("Frequency")

plt.show()


#Bivariate -----------------------------------------------
# Separate classes
mask0 = df["Outcome"] == 0
mask1 = df["Outcome"] == 1

plt.figure()

plt.scatter(df.loc[mask0, "Glucose"],
            df.loc[mask0, "BMI"],
            alpha=0.6,
            label="No Diabetes (0)")

plt.scatter(df.loc[mask1, "Glucose"],
            df.loc[mask1, "BMI"],
            alpha=0.6,
            label="Diabetes (1)")

plt.xlabel("Glucose")
plt.ylabel("BMI")
plt.title("Glucose vs BMI")
plt.legend()

plt.show()


#-BoxPlot----
plt.figure()

data = [
    df[df["Outcome"] == 0]["Glucose"],
    df[df["Outcome"] == 1]["Glucose"]
]

plt.boxplot(data, tick_labels=["No Diabetes", "Diabetes"])

plt.title("Glucose Distribution by Outcome")
plt.ylabel("Glucose")


#violionj plot

plt.figure()

plt.violinplot(data, showmeans=True, showmedians=True)
plt.xticks([1, 2], ["No Diabetes", "Diabetes"])

plt.title("Glucose Distribution by Outcome")
plt.ylabel("Glucose")

plt.show()



#----MultiVariant
#---parallel plot


features = [col for col in df.columns if col != "Outcome"]
# Standardize
df_scaled = df.copy()
df_scaled[features] = (df[features] - df[features].mean()) / df[features].std()

df_scaled["Outcome"] = df_scaled["Outcome"].map({0: "No Diabetes", 1: "Diabetes"})

plt.figure(figsize=(10, 5))
parallel_coordinates(df_scaled, "Outcome", alpha=0.3, color=("#556270", "#C7F464"))

plt.title("Parallel Coordinates Plot (Standardized Features)")
plt.ylabel("Standardized Value (Z-score)")
plt.xticks(rotation=90)

plt.show()

#3d scatter plot

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

mask0 = df["Outcome"] == 0
mask1 = df["Outcome"] == 1

ax.scatter(df.loc[mask0, "Glucose"],
           df.loc[mask0, "BMI"],
           df.loc[mask0, "Age"],
           alpha=0.6,
           label="No Diabetes")

ax.scatter(df.loc[mask1, "Glucose"],
           df.loc[mask1, "BMI"],
           df.loc[mask1, "Age"],
           alpha=0.6,
           label="Diabetes")

ax.set_xlabel("Glucose")
ax.set_ylabel("BMI")
ax.set_zlabel("Age")
ax.set_title("3D Scatter Plot")

ax.legend()

plt.show()

#----correlation heatmap
# Compute correlation matrix
corr_matrix = df.corr()

plt.figure(figsize=(8, 6))

plt.imshow(corr_matrix)

plt.colorbar()

plt.xticks(range(len(corr_matrix.columns)), corr_matrix.columns, rotation=90)
plt.yticks(range(len(corr_matrix.columns)), corr_matrix.columns)

plt.title("Correlation Matrix Heatmap")

plt.show()