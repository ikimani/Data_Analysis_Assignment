# data_analysis.py
# Author: Hadassa Kimani
# Project: Data Analysis and Visualization using Pandas and Matplotlib
# Description: Loads, explores, analyzes, and visualizes the Iris dataset.
# ------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

def main():
    try:
        print("🌸 Welcome to the Iris Data Analysis Project 🌸\n")

        # -------------------------------
        # Task 1: Load and Explore Dataset
        # -------------------------------
        iris = load_iris(as_frame=True)
        df = iris.frame  # Convert to pandas DataFrame
        df['species'] = iris.target_names[iris.target]

        print("✅ Dataset loaded successfully!\n")
        print("First five rows of the dataset:\n", df.head(), "\n")

        # Check for missing values
        print("Checking for missing values:\n", df.isnull().sum(), "\n")

        # Clean missing values (none in Iris, but included for structure)
        df.dropna(inplace=True)
        print("✅ Missing values handled (if any).\n")

        # -------------------------------
        # Task 2: Basic Data Analysis
        # -------------------------------
        print("📊 Basic Statistics:\n", df.describe(), "\n")

        # Group by species and compute mean of numerical columns
        grouped = df.groupby("species").mean(numeric_only=True)
        print("Average measurements per species:\n", grouped, "\n")

        # -------------------------------
        # Task 3: Data Visualization
        # -------------------------------
        print("📈 Generating visualizations...\n")
        sns.set_style("whitegrid")

        # 1. Line Chart – comparing sepal length across samples
        plt.figure(figsize=(8, 4))
        plt.plot(df.index, df['sepal length (cm)'], color='purple', label='Sepal Length')
        plt.title("Line Chart: Sepal Length Trend Across Samples")
        plt.xlabel("Sample Index")
        plt.ylabel("Sepal Length (cm)")
        plt.legend()
        plt.tight_layout()
        plt.show()
        print("Insight: The sepal length varies across samples but follows distinct ranges for each species.\n")

        # 2. Bar Chart – average petal length per species
        plt.figure(figsize=(6, 4))
        sns.barplot(x=grouped.index, y=grouped['petal length (cm)'], palette='viridis')
        plt.title("Bar Chart: Average Petal Length per Species")
        plt.xlabel("Species")
        plt.ylabel("Average Petal Length (cm)")
        plt.tight_layout()
        plt.show()
        print("Insight: Iris-virginica generally has the longest petals.\n")

        # 3. Histogram – distribution of sepal width
        plt.figure(figsize=(6, 4))
        plt.hist(df['sepal width (cm)'], bins=15, color='teal', edgecolor='black')
        plt.title("Histogram: Distribution of Sepal Width")
        plt.xlabel("Sepal Width (cm)")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()
        print("Insight: Most flowers have sepal width around 3 cm.\n")

        # 4. Scatter Plot – sepal length vs petal length
        plt.figure(figsize=(6, 4))
        sns.scatterplot(
            data=df,
            x='sepal length (cm)',
            y='petal length (cm)',
            hue='species',
            palette='deep'
        )
        plt.title("Scatter Plot: Sepal Length vs Petal Length by Species")
        plt.xlabel("Sepal Length (cm)")
        plt.ylabel("Petal Length (cm)")
        plt.legend(title="Species")
        plt.tight_layout()
        plt.show()
        print("Insight: A strong positive relationship exists between sepal length and petal length.\n")

        print("✅ Analysis complete! All visualizations displayed successfully.\n")
        print("🌍 Data exploration finished — A person is a person through other persons (Ubuntu). 🌍")

    except FileNotFoundError:
        print("❌ Error: Dataset file not found.")
    except Exception as e:
        print(f"⚠️ An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()
