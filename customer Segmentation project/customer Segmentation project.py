import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

df = pd.read_csv(r"C:\Users\azmeer\Desktop\Sk Learn\Mall_Customers.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

df = df.drop_duplicates()

numeric_cols = df.select_dtypes(include=np.number).columns

df[numeric_cols] = df[numeric_cols].fillna(
    df[numeric_cols].median()
)

print("\nCustomer Gender Distribution:")
print(df["Gender"].value_counts())

sns.countplot(data=df, x="Gender")
plt.title("Customer Gender Distribution")
plt.show()

sns.histplot(df["Age"], kde=True)
plt.title("Age Distribution")
plt.show()

sns.histplot(df["Annual Income (k$)"], kde=True)
plt.title("Annual Income Distribution")
plt.show()

sns.histplot(df["Spending Score (1-100)"], kde=True)
plt.title("Spending Score Distribution")
plt.show()

sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.show()

X = df[
    ["Annual Income (k$)", "Spending Score (1-100)"]
]

print("\nSelected Features:")
print(X.head())

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nScaled Data:")
print(X_scaled[:5])

wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker="o")

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.show()

kmeans = KMeans(
    n_clusters=5,
    init="k-means++",
    random_state=42,
    n_init=10
)

y_kmeans = kmeans.fit_predict(X_scaled)

df["Cluster"] = y_kmeans

print("\nCustomer Clusters:")
print(df[["Annual Income (k$)",
          "Spending Score (1-100)",
          "Cluster"]].head(10))

plt.figure(figsize=(10, 6))

sns.scatterplot(
    x=X_scaled[:, 0],
    y=X_scaled[:, 1],
    hue=y_kmeans,
    palette="viridis",
    s=80
)

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=250,
    marker="X",
    color="red",
    label="Centroids"
)

plt.title("Customer Segmentation Using K-Means")
plt.xlabel("Scaled Annual Income")
plt.ylabel("Scaled Spending Score")
plt.legend()
plt.show()

score = silhouette_score(X_scaled, y_kmeans)

print("\nSilhouette Score:", score)

cluster_analysis = df.groupby("Cluster").agg({
    "Age": "mean",
    "Annual Income (k$)": "mean",
    "Spending Score (1-100)": "mean",
    "CustomerID": "count"
})

cluster_analysis = cluster_analysis.rename(
    columns={"CustomerID": "Number of Customers"}
)

print("\nCluster Analysis:")
print(cluster_analysis.round(2))

cluster_analysis[
    ["Annual Income (k$)", "Spending Score (1-100)"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Average Income and Spending by Cluster")
plt.ylabel("Average Value")
plt.xticks(rotation=0)
plt.show()

df.to_csv("Customer_Segmentation_Results.csv", index=False)

cluster_analysis.to_csv("Cluster_Analysis.csv")

print("\nProject Completed Successfully!")
print("Results saved to CSV files.")