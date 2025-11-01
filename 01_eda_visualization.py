# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: magic_args,-all
#     formats: ipynb,py:light
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# + [markdown] magic_args="[markdown]"
# ## 1. Setup
# -

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# + [markdown] magic_args="[markdown]"
# ## 2. Load and Inspect the Data

# +
filepath = 'train.csv'

try:
    df = pd.read_csv(filepath)
    print(f"File '{filepath}' loaded sucessfully!")
    print(f"Data shape: {df.shape[0]} rows, {df.shape[1]} columns.")
except FileNotFoundError:
    print(f"Error: The file '{filepath}' was not found.")
    print("Please make sure 'train.csv' is in the same directory as your notebook.")
except Exception as e:
    print(f"An error occurred: {e}")

# + [markdown] magic_args="[markdown]"
# ### Initial Inspection
# -

# Show all columns, data types, and non-null counts
df.info()

# Show the first 5 rows to get a feel for the data
df.head()

# + [markdown] magic_args="[markdown]"
# ## 3. Visualization: Question 1 (Univariate Analysis)
#
# ### How are the sale prices distributed?
#
# We look at *one variable* (`SalePrice`) to see its "shape." A **Histogram** is the perfect tool.

# +
# Create the 'canvas' for the plot
plt.figure(figsize=(10, 6))

# Use Seaborn to draw the plot
# kde=True adds the smooth line (Kernel Density Estimate)
sns.histplot(data=df, x='SalePrice', kde=True)

# Use Matplotlib to add the title and labels
plt.title('Distribution of House Sale Prices', fontsize=16)
plt.xlabel('Sale Price (in $)', fontsize=12)
plt.ylabel('Frequency (Count)', fontsize=12)

# Show the plot directly in the notebook
plt.show()

# + [markdown] magic_args="[markdown]"
# **Hnsight:** The plot is "right-skewed."  Most houses are clustered on the left (lower-to-average price), with a long "tail" of expensive houses.

# + [markdown] magic_args="[markdown]"
# ## 4. Visualization: Question 2 (Bivariate Analysis)
#
# ### Does a bigger house (living area) sell for more?
#
# We use a **Scatter Plot** to compare two *numerical* variables (`GrLivArea` vs. `SalePrice`).

# +
plt.figure(figsize=(10, 6))

# 'alpha=0.6' makes the dots slightly transparent to see density
sns.scatterplot(data=df, x='GrLivArea', y='SalePrice', alpha=0.6)

plt.title('Sale Price vs. Gross Living Area', fontsize=16)
plt.xlabel('Gross Living Area (sq ft)', fontsize=12)
plt.ylabel('Sale Price (in $)', fontsize=12)

plt.show()

# + [markdown] magic_args="[markdown]"
# **Insight:** Yes! There is a clear, strong, positive correlation. As `GrLivArea` goes up, `SalePrice` goes up. This will be a great feature for our model.
#
# %% [markdown]
# ## 5. Visualization: Question 3 (Bivariate Analysis)
#
# ### How do prices vary by Neighborhood?
#
# We use a **Box Plot** to compare a *Categorical* variable (`Neighborhood`)
# with a *Numerical* one (`SalePrice`). This plot can be very messy, so let's
# first find the 10 most common neighborhoods.

# +
# A. Find the median price for *each* neighborhood
median_prices = df.groupby('Neighborhood')[
    'SalePrice'].median().sort_values(ascending=False)

# B. Get the names of the 10 most expensive ones
top_10_expensive_neighborhoods = median_prices.nlargest(10).index

# C. Use Pandas filtering to create a new DataFrame
df_top_10_expensive = df[df['Neighborhood'].isin(
    top_10_expensive_neighborhoods)]

print(f"Top 10 most *expensive* neighborhoods (by median price): {
      list(top_10_expensive_neighborhoods)}")

# Now, let's plot the data for only these 10 neighborhoods
plt.figure(figsize=(12, 7))

# We use our new df_top_10_expensive DataFrame here
# We also add 'order=' to sort the plot from most to least expensive
sns.boxplot(data=df_top_10_expensive, x='Neighborhood',
            y='SalePrice', order=top_10_expensive_neighborhoods)

plt.title('Sale Price by Top 10 Most Expensive Neighborhoods', fontsize=16)
plt.xlabel('Neighborhood', fontsize=12)
plt.ylabel('Sale Price (in $)', fontsize=12)

# Rotate the x-axis labels so they don't overlap
plt.xticks(rotation=45)

plt.show()

# + [markdown] magic_args="[markdown]"
# **Insight:** "Location, location, location!" The difference is huge. Our plot clearly shows that neighborhoods like `NoRidge` and `NridgHt` are dramatically more expensive than the average. `Neighborhood` is another excellent predictor.
