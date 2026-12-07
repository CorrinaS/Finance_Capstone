import pandas as pd

# 1. LOAD
df = pd.read_csv("data/capstone_finance.csv")

print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# 2. DATA CLEANING

print(df["Industry"].value_counts())
print(df["Region"].value_counts())
print(df["Loan Status"].value_counts())
print(df.duplicated().sum())

# Standardize column names for consistent access
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

print(df.columns)
# Standardize industry names to ingore seperate groups
df["industry"] = df["industry"].str.strip().str.title()

print(df["industry"].value_counts())

# Correct industry spelling errors for accurate totals
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

print(df["industry"].value_counts())
# Remove duplicate records to avoid counting the loans twice
df = df.drop_duplicates()

print("Clean shape:", df.shape)

# Convert currency values to numbers for financial calculations
df["loan_amount"] = pd.to_numeric(
    df["loan_amount"].str.replace("$", "", regex=False).str.replace(",", "")
)
# Keep negative profits because they represent financial losses.
df["profit"] = pd.to_numeric(
    df["profit"].str.replace("$", "", regex=False).str.replace(",", "")
)

print(df.dtypes)

# Convert dates and mark invalid dates as missing
df["application_date"] = pd.to_datetime(
df["application_date"], format="mixed", errors="coerce"
)

print(df.dtypes)
print(df.isnull().sum())

# Preserve loans with missing regions and estimate credit scores using median
df["region"] = df["region"].fillna("Unknown")

df["credit_score"] = df["credit_score"].fillna(
    df["credit_score"].median()
)

print(df.isnull().sum())

# Check unusual employee counts
print(df["employees"].nlargest(10))

print(df["employees"].describe())

# Replacing unrealistic employee counts with missing values to avoid unorganized statistics
df.loc[df["employees"] == 9999, "employees"] = float("nan")

print(df["employees"].describe())

# Save cleaned dataset
df.to_csv("data/capstone_finance_clean.csv", index=False)

print("Cleaned dataset saved")
print(df.shape)
print(df.isnull().sum())

# 3. ANALYSIS

# Calculate financial summary statistics
print("Total loan amount:", df["loan_amount"].sum())

print("Average loan amount:", df["loan_amount"].mean())

print("Total profit:", df["profit"].sum())

print("Average interest rate:", df["interest_rate"].mean())

# Analyze loan status
print(df["loan_status"].value_counts())

# Calculate default rate
default_rate = (df["loan_status"] == "Default").mean() * 100

print("Default rate:", round(default_rate, 2), "%")

# Analyze profit by industry
profit_by_industry = df.groupby("industry")["profit"].sum()

print(profit_by_industry.sort_values(ascending=False))

# Calculate default rate by industry
default_by_industry = df.groupby("industry")["loan_status"].apply(
    lambda x: (x == "Default").mean() * 100
)

print(default_by_industry.sort_values(ascending=False).round(2))

# Analyze profit by region
profit_by_region = df.groupby("region")["profit"].sum()

print(profit_by_region.sort_values(ascending=False))

# 4. VISUALIZATIONS

import matplotlib.pyplot as plt

# Chart 1: Profit by industry
profit_by_industry.sort_values().plot(
    kind="barh", color="steelblue"
)

plt.title("Total Profit by Industry")
plt.xlabel("Profit ($)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/profit_by_industry.png")
plt.close()

# Chart 2: Default rate by industry
default_by_industry.sort_values().plot(
    kind="barh", color="orange"
)

plt.title("Default Rate by Industry")
plt.xlabel("Default Rate (%)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/default_by_industry.png")
plt.close()

# Chart 3: Profit by region
profit_by_region.sort_values().plot(
    kind="barh", color="seagreen"
)

plt.title("Total Profit by Region")
plt.xlabel("Profit ($)")
plt.ylabel("Region")
plt.tight_layout()
plt.savefig("charts/profit_by_region.png")
plt.close()

# 5. BUSINESS FINDINGS

# Finding 1: Technology generated the most profit,
# while restaurants experienced the greatest losses.

# Finding 2: Restaurants had the highest default
# rate at 19.77%, compared to healthcare at 5.03%.

# Finding 3: Tampa Bay was the most profitable
# region, while Central Florida had the largest loss.

# Business recommendation:
# The bank should review its lending requirements
# for high-risk industries and investigate opportunities
# in more profitable industries and regions.