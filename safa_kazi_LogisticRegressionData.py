#!/usr/bin/env python
# coding: utf-8

# In[46]:


import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.outliers_influence import variance_inflation_factor
from IPython.display import display
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import seaborn as sns
from sklearn.metrics import accuracy_score


# In[47]:


csv_path = "/Users/safaranim/Desktop/DEBT BY UNT/SEMESTER 2 - FALL 2025/DSCI 5240.007 DATA MINING AND MACHINE LEARNING/LOGISTIC REGRESSION DATA/Logistic Regression Data.csv"
csv_path = "/Users/safaranim/Desktop/DEBT BY UNT/SEMESTER 2 - FALL 2025/DSCI 5240.007 DATA MINING AND MACHINE LEARNING/LOGISTIC REGRESSION DATA/processed_q1.csv"
df = pd.read_csv(csv_path)


# In[48]:


#1

def preprocess_q1(
    csv_path: str,
    scale_cols = ["JoiningYear", "Age", "ExperienceInCurrentDomain"],
    target_col = "LeaveOrNot",
    save_path: str | None = None):
    df = pd.read_csv(csv_path)

    # Scale to [0,1]
    scaler = MinMaxScaler()
    df[scale_cols] = scaler.fit_transform(df[scale_cols])

    # Dummy-encode remaining (n-1)
    cat_cols = [c for c in df.columns if c not in scale_cols + [target_col]]
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    if save_path:
        df_encoded.to_csv(save_path, index=False)

    return df_encoded, df_encoded.shape[1]

processed_df, total_cols = preprocess_q1(
    "/Users/safaranim/Desktop/DEBT BY UNT/SEMESTER 2 - FALL 2025/DSCI 5240.007 DATA MINING AND MACHINE LEARNING/LOGISTIC REGRESSION DATA/Logistic Regression Data.csv",
    save_path="processed_q1.csv")
print("Total columns after encoding (including target):", total_cols)
print("Columns:", list(processed_df.columns))


# In[49]:


#2

# Correlations (absolute)
corr = processed_df.corr().abs()

# For each column, find the single most-correlated (excluding itself)
rows = []
for col in corr.columns:
    partner = corr[col].drop(labels=[col]).idxmax()
    val = corr.loc[col, partner]
    rows.append({"variable": col, "most_correlated_with": partner, "correlation": float(val)})

# Print table for ALL variables
top_corr_df = pd.DataFrame(rows).sort_values("correlation", ascending=False).reset_index(drop=True)

print(top_corr_df)


# In[50]:


#3
# VIF Calculation Function
def calculate_vif_uncentered(X):
    vif_data = pd.DataFrame()
    vif_data["Feature"] = X.columns
    # VIF is calculated directly on the X matrix
    # Ensure X.values is numeric before passing to variance_inflation_factor
    vif_data["VIF"] = [variance_inflation_factor(X.values.astype(float), i) for i in range(X.shape[1])]

    return vif_data.sort_values(by="VIF", ascending=False)

# Define X
X = processed_df.drop(columns=["LeaveOrNot"])

# Calculate and Order VIF
vif_results_uncentered = calculate_vif_uncentered(X)

print("\nVIF Results (Highest to Lowest)")
print(vif_results_uncentered.to_string(index=False))


# In[51]:


#4

# Use the VIF results from the previous step
# vif_table = vif_sorted.copy() # Use the vif_sorted from cell 3

print("Initial VIF:")
print(vif_results_uncentered, "\n") # Changed from vif_table to vif_sorted

# Check if any variables have VIF > 10.
# Based on the output of Cell 3, there are no variables with VIF > 10.
# Therefore, the iterative removal loop is not needed.

# Final highest VIF after all removals
final_highest_vif = vif_results_uncentered["VIF"].iloc[0] # Changed from vif_table to vif_sorted
print(f"\nFinal highest VIF (after removals): {final_highest_vif:.2f}")


# In[52]:


#5

# Proportion of 1's in the target variable LeaveOrNot
prop_ones = df["LeaveOrNot"].mean()

print(f"Proportion of 1's in LeaveOrNot: {prop_ones:.3f}")


# In[53]:


#7

# Compute correlations with target
corr_target = (
    processed_df.drop(columns=['LeaveOrNot']) # Drop the target column
    .corrwith(processed_df['LeaveOrNot']) # Calculate correlation with the target column
    .abs()
    .sort_values(ascending=False))

print("\nCorrelation with LeaveOrNot (descending):")
print(corr_target)


# In[54]:


#8

#Train/Test Split (70/30)
# X = strongest single predictor
X = processed_df[["Age"]]
y = processed_df["LeaveOrNot"]

# 70/30 split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.30, random_state=0)

#Fit Logistic Regression Model (statsmodels)
# Add constant for intercept
X_train_sm = sm.add_constant(X_train)

model1 = sm.Logit(y_train, X_train_sm).fit()
print(model1.summary())

#Predict on Validation Set
X_val_sm = sm.add_constant(X_val)
y_pred_prob = model1.predict(X_val_sm)

# Convert probabilities to class predictions (threshold = 0.5)
y_pred = (y_pred_prob >= 0.5).astype(int)

cm = confusion_matrix(y_val, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Model 1 (Using Age Only)")
plt.show()


# In[55]:


#9

# Dependent and independent variables
y = processed_df["LeaveOrNot"]
X = processed_df.drop(columns=["LeaveOrNot"])

# Ensure every column is numeric
X = X.apply(pd.to_numeric, errors="coerce").astype(float)
y = y.astype(float)

# Drop any rows where coercion introduced NA
valid = X.notna().all(axis=1) & y.notna()
X = X.loc[valid]
y = y.loc[valid]

# Add constant while retaining column names
X_const = sm.add_constant(X)

# print(X_const.dtypes); print(y.dtype)

# Fit logistic regression WITH VARIABLE NAMES
model2 = sm.Logit(y, X_const).fit()
print(model2.summary())

results = model2.summary2().tables[1]

# Identify significance
significant_vars = results[results["P>|z|"] < 0.05]
nonsignificant_vars = results[results["P>|z|"] >= 0.05]

print("\nSignificant Variables (p < 0.05)")
print(significant_vars.index.tolist())

print("\nNon-Significant Variables (p ≥ 0.05)")
print(nonsignificant_vars.index.tolist())


# In[56]:


#10

# 1) Use the SAME split as before (70/30, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.30, random_state=0)

# 2) Fit the FULL model on the TRAINING SET to detect significant vars
X_train_const = sm.add_constant(X_train)
full_model = sm.Logit(y_train, X_train_const).fit(disp=False)

# 3) Determine significant vs non-significant at 0.05
tbl = full_model.summary2().tables[1]
sig_tbl = tbl[tbl["P>|z|"] < 0.05]
nonsig_tbl = tbl[tbl["P>|z|"] >= 0.05]

# Decide if intercept is significant
intercept_significant = "const" in sig_tbl.index

# Build list of significant predictors (exclude 'const' from the list)
significant_vars = [v for v in sig_tbl.index.tolist() if v != "const"]

# 4) Fit the REDUCED model on TRAINING SET
if intercept_significant:
    Xr_train = sm.add_constant(X_train[significant_vars])
    reduced_model = sm.Logit(y_train, Xr_train).fit(disp=False)
else:
    Xr_train = X_train[significant_vars]  # no intercept if it was not significant
    reduced_model = sm.Logit(y_train, Xr_train).fit(disp=False)

# 5) Report pseudo R^2 on training set, rounded to 3 decimals
pseudo_r2 = reduced_model.prsquared
print("Significant variables kept:", significant_vars)
print(f"Intercept kept: {intercept_significant}")
print(f"Pseudo R-squared (training): {pseudo_r2:.3f}")


# In[57]:


#11

# X_train_reduced = X_train[significant_vars]
X_train_reduced = Xr_train
y_train_reduced = y_train

# Logistic regression - no intercept, no penalty
model_sklearn = LogisticRegression(
    penalty=None,
    fit_intercept=False,
    solver='lbfgs',
    max_iter=1000)

model_sklearn.fit(X_train_reduced, y_train_reduced)

# Extract coefficients
coeffs = model_sklearn.coef_

coef_table = pd.DataFrame({
    "Variable": significant_vars,
    "Coefficient": coeffs.flatten(),
    "Abs(Coefficient)": np.abs(coeffs.flatten())})

print("\n=== Scikit-Learn Coefficients ===")
print(coef_table)

highest_coef = coef_table["Abs(Coefficient)"].max()
print(f"\nHighest Absolute Coefficient: {highest_coef:.3f}")


# In[58]:


#12

# Prepare validation set using the same significant variables
X_val_reduced = X_val[significant_vars]
y_val_true = y_val

# Predict using sklearn model
y_val_pred = model_sklearn.predict(X_val_reduced)

# Compute accuracy
accuracy = accuracy_score(y_val_true, y_val_pred)

print(f"Validation Accuracy: {accuracy:.3f}")


# In[59]:


#13

# Training accuracy
y_train_pred = model_sklearn.predict(X_train_reduced)
train_accuracy = accuracy_score(y_train, y_train_pred)

# Validation accuracy (already have y_val_pred from Q12)
val_accuracy = accuracy_score(y_val, y_val_pred)

print(f"Training Accuracy: {train_accuracy:.3f}")
print(f"Validation Accuracy: {val_accuracy:.3f}")


# In[63]:


#15

# Extract Maximum P-value
# Extract the P>|z| column from the summary table
p_values = model2.summary2().tables[1]['P>|z|']

# Find the maximum P-value
max_p_value = p_values.max()

print("Model 2 Summary")
print(model2.summary())
print(f"\nMaximum P-value (including intercept): {max_p_value:.3f}")

