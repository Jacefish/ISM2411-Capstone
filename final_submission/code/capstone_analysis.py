import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the finance dataset
df = pd.read_csv("data/capstone_finance.csv")
# Convert money columns to numbers
df["Loan Amount"] = pd.to_numeric(df["Loan Amount"].str.replace(r"[$,]", "", regex=True))
df["Profit"] = pd.to_numeric(df["Profit"].str.replace(r"[$,]", "", regex=True))
# Clean up category names
df["Industry"] = df["Industry"].str.title().str.strip()
df["Region"] = df["Region"].str.title().str.strip()
# Inspect the dataset
print("Dataset shape:")
print(df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe())
# Explore business performance by industry
print("\nProfit by Industry:")
print(df.groupby("Industry")["Profit"].agg(["mean", "sum", "count"]))

# Explore business performance by region
print("\nProfit by Region:")
print(df.groupby("Region")["Profit"].agg(["mean", "sum", "count"]))

# Compare loan statuses
print("\nLoan Status Breakdown:")
print(df["Loan Status"].value_counts())

# Explore loan amounts and profits
print("\nLoan Amount and Profit:")
print(df[["Loan Amount", "Profit"]].describe())
# Create a chart showing average profit by industry
industry_profit = df.groupby("Industry")["Profit"].mean()

plt.figure(figsize=(10, 6))
industry_profit.plot(kind="bar")

plt.title("Average Profit by Industry")
plt.xlabel("Industry")
plt.ylabel("Average Profit ($)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("charts/profit_by_industry.png")
plt.show()
# Create a chart showing average profit by region
region_profit = df.groupby("Region")["Profit"].mean()

plt.figure(figsize=(10, 6))
region_profit.plot(kind="bar")

plt.title("Average Profit by Region")
plt.xlabel("Region")
plt.ylabel("Average Profit ($)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("charts/profit_by_region.png")
plt.show()
# Create a pie chart for loan status
loan_status = df["Loan Status"].value_counts()

plt.figure(figsize=(8, 8))
loan_status.plot(kind="pie", autopct="%1.1f%%")

plt.title("Loan Status Breakdown")
plt.ylabel("")

plt.savefig("charts/loan_status.png")
plt.show()
# Create a scatter plot comparing loan amount and profit
plt.figure(figsize=(10, 6))

plt.scatter(df["Loan Amount"], df["Profit"], alpha=0.5)

plt.title("Loan Amount vs. Profit")
plt.xlabel("Loan Amount ($)")
plt.ylabel("Profit ($)")
plt.tight_layout()

plt.savefig("charts/loan_amount_vs_profit.png")
plt.show()
# Handle missing values
df["Region"] = df["Region"].fillna("Unknown")
df["Industry"] = df["Industry"].fillna("Unknown")
df["Credit Score"] = df["Credit Score"].fillna(df["Credit Score"].median())

# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())
# Additional business analysis
print("\n===== BUSINESS ANALYSIS =====")

print("\nAverage Loan Amount:")
print(df["Loan Amount"].mean())

print("\nAverage Profit:")
print(df["Profit"].mean())

print("\nMost Common Industry:")
print(df["Industry"].mode()[0])

print("\nMost Common Region:")
print(df["Region"].mode()[0])

print("\nAverage Credit Score:")
print(df["Credit Score"].mean())

print("\nLoan Status Percentages:")
print(df["Loan Status"].value_counts(normalize=True) * 100)
# Compare average profit by loan status
print("\nAverage Profit by Loan Status:")
print(df.groupby("Loan Status")["Profit"].agg(["mean", "count"]))
# Average profit by loan status
status_profit = df.groupby("Loan Status")["Profit"].mean()

plt.figure(figsize=(10, 6))
status_profit.plot(kind="bar")

plt.title("Average Profit by Loan Status")
plt.xlabel("Loan Status")
plt.ylabel("Average Profit ($)")
plt.axhline(y=0, color="black", linestyle="--")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("charts/profit_by_loan_status.png")
plt.show()