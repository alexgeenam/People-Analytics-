import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
from factor_analyzer import FactorAnalyzer
import statsmodels.api as sm
from scipy import stats
import pingouin as pg

"""
Import the Dataset
==================
"""

data = pd.read_csv('/Users/samanthamartin/Desktop/EDHEC/Operations Analytics/Operations Analytics/Database_individual_assignment.csv')
data


"""
Create Objects for Chosen Variables
====================================
"""

# Burnout 
burnout = data[['burna_t0', 'burnb_t0', 'burnc_t0', 'burnd_t0',
                 'burne_t0', 'burnf_t0', 'burng_t0', 'burnh_t0',
                 'burni_t0', 'burng_t1', 'burna_t1', 'burnh_t1',
                 'burng_t2', 'burna_t2', 'burnh_t2', 'burng_t3',
                 'burna_t3', 'burnh_t3', 'burng_t4', 'burna_t4',
                 'burnh_t4']]
burnout


# Engagement
engagement = data[['enga_t1', 'engb_t1', 'engc_t1',
                    'enga_t2', 'engb_t2', 'engc_t2',
                    'enga_t3', 'engb_t3', 'engc_t3',
                    'enga_t4', 'engb_t4', 'engc_t4']]
engagement 

# Performance 
performance = data[['perfa_t0', 'perfb_t0', 'perfc_t0', 'perfd_t0',
                    'perfa_t1', 'perfb_t1', 'perfc_t1', 'perfd_t1',
                    'perfa_t2', 'perfb_t2', 'perfc_t2', 'perfd_t2',
                    'perfa_t3', 'perfb_t3', 'perfc_t3', 'perfd_t3',
                    'perfa_t4', 'perfb_t4', 'perfc_t4', 'perfd_t4']]
performance

# Self Efficacy
self_efficacy = data[['selfa_t0', 'selfb_t0', 'selfc_t0', 'selfd_t0', 'selfe_t0', 'selff_t0', 'selfg_t0', 'selfh_t0', 'selfi_t0', 'selfj_t0',
                      'selfa_t1', 'selfd_t1', 'selfe_t1', 'selff_t1', 'selfg_t1', 'selfj_t1',
                      'selfa_t2', 'selfd_t2', 'selfe_t2', 'selff_t2', 'selfg_t2', 'selfj_t2',
                      'selfa_t3', 'selfd_t3', 'selfe_t3', 'selff_t3', 'selfg_t3', 'selfj_t3',
                      'selfa_t4', 'selfd_t4', 'selfe_t4', 'selff_t4', 'selfg_t4', 'selfj_t4']]
self_efficacy

# Negative Effects
negative_effects = data[[
    'nega_t0','negb_t0','negc_t0','negd_t0','nege_t0','negf_t0','negg_t0','negh_t0','negi_t0','negj_t0',
    'nega_t1','negb_t1','negc_t1','negd_t1','nege_t1','negf_t1','negg_t1','negh_t1','negi_t1','negj_t1',
    'nega_t2','negb_t2','negc_t2','negd_t2','nege_t2','negf_t2','negg_t2','negh_t2','negi_t2','negj_t2',
    'nega_t3','negb_t3','negc_t3','negd_t3','nege_t3','negf_t3','negg_t3','negh_t3','negi_t3','negj_t3',
    'nega_t4','negb_t4','negc_t4','negd_t4','nege_t4','negf_t4','negg_t4','negh_t4','negi_t4','negj_t4'
]]
negative_effects


"""
Create Final Dataframe with Chosen Variables
=============================================
"""

final_data = pd.concat([burnout, engagement, performance, self_efficacy, negative_effects], axis=1)
final_data


"""
Summary Statistics & Data Checks
=================================
"""

final_data.describe()

# Find the data types of each column
final_data.dtypes

# Display the first few rows of the dataset
final_data.head()

# Convert all columns to numeric
final_data = final_data.apply(pd.to_numeric, errors='coerce')
final_data


"""
Missing Values
==============
"""

# Check for missing values 
missing_values = final_data.isnull().sum(axis = 0)

# Find the percentage of missing values - in this case we have 20% of our data missing 
missing_values = (final_data.isnull().sum().sum() / (final_data.shape[0] * final_data.shape[1])) * 100
missing_values

# Visualise the missing values 
sns.heatmap(final_data.isnull(), cbar=False)


"""
Imputation of Missing Values
=============================
"""

final_data = final_data.fillna(final_data.mean())
final_data

# Re-count the number of missing values 
missing_values = final_data.isnull().sum(axis = 0)
missing_values

# Visualise the missing values 
sns.heatmap(final_data.isnull(), cbar=False)

# Summary Statistics
final_data.describe()


"""
Factor Analysis
===============
"""

# Check how many columns are there 
num_columns = final_data.shape[1]
print(num_columns)

# Plot the correlation matrix
plt.figure(figsize=(20,10))
c = final_data.corr()
sns.heatmap(c)


"""
Composite Scores & Cronbach's Alpha
=====================================
"""

# Create composite scores for the main constructs
composite_df = pd.DataFrame()

# Burnout items
burn_cols = [col for col in final_data.columns if col.startswith('burn')]
composite_df['Burnout'] = final_data[burn_cols].mean(axis=1)
alpha_burn = pg.cronbach_alpha(data=final_data[burn_cols])
print(f"Burnout: {len(burn_cols)} items, Cronbach's α = {alpha_burn[0]:.3f}")

# Engagement items
eng_cols = [col for col in final_data.columns if col.startswith('eng')]
composite_df['Engagement'] = final_data[eng_cols].mean(axis=1)
alpha_eng = pg.cronbach_alpha(data=final_data[eng_cols])
print(f"Engagement: {len(eng_cols)} items, Cronbach's α = {alpha_eng[0]:.3f}")

# Performance items
perf_cols = [col for col in final_data.columns if col.startswith('perf')]
composite_df['Performance'] = final_data[perf_cols].mean(axis=1)
alpha_perf = pg.cronbach_alpha(data=final_data[perf_cols])
print(f"Performance: {len(perf_cols)} items, Cronbach's α = {alpha_perf[0]:.3f}")

# Self items
self_cols = [col for col in final_data.columns if col.startswith('self')]
composite_df['Self'] = final_data[self_cols].mean(axis=1)
alpha_self = pg.cronbach_alpha(data=final_data[self_cols])
print(f"Self: {len(self_cols)} items, Cronbach's α = {alpha_self[0]:.3f}")

# Negative items
neg_cols = [col for col in final_data.columns if col.startswith('neg')]
composite_df['Negative'] = final_data[neg_cols].mean(axis=1)
alpha_neg = pg.cronbach_alpha(data=final_data[neg_cols])
print(f"Negative: {len(neg_cols)} items, Cronbach's α = {alpha_neg[0]:.3f}")

print(f"\n✓ Reduced from {final_data.shape[1]} items to {composite_df.shape[1]} constructs")
print("\nComposite scores preview:")
print(composite_df.head())


"""
Scree Plot
==========
"""

# Factor analysis on the 5 composite scores (more manageable)
fa = FactorAnalyzer(n_factors=5, rotation='varimax')
fa.fit(composite_df)

# Get eigenvalues
ev, _ = fa.get_eigenvalues()

# Scree plot
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(ev)+1), ev, 'bo-')
plt.axhline(y=1, color='r', linestyle='--', label='Eigenvalue = 1')
plt.xlabel('Factor Number')
plt.ylabel('Eigenvalue')
plt.title('Scree Plot - Composite Scores')
plt.legend()
plt.grid()
plt.show()

print(f"Number of factors with eigenvalue > 1: {sum(ev > 1)}")

# Sort eigenvalues
sorted(ev)


"""
Factor Loadings & Variable Reduction
=====================================
"""

# Run factor analysis
fa = FactorAnalyzer(n_factors=2, rotation='varimax')
fa.fit(final_data)

# Get loadings
loadings = pd.DataFrame(
    fa.loadings_,
    index=final_data.columns,
    columns=['Factor1', 'Factor2']
)

# Identify variables with high loadings (>0.4) on either factor
threshold = 0.4
high_loading_vars = loadings[
    (loadings['Factor1'].abs() > threshold) | 
    (loadings['Factor2'].abs() > threshold)
].index.tolist()

# Create new dataframe with only those variables
reduced_df = final_data[high_loading_vars]

print(f"Kept {len(high_loading_vars)} variables out of {final_data.shape[1]}")
print(reduced_df.head())
reduced_df

# Check the columns in the reduced dataframe
print(reduced_df.columns)


"""
Construct Average Scores
=========================
"""

# Create an average column just for burnout 
reduced_df['burnout'] = reduced_df['burnf_t0'] + reduced_df['burng_t2'] + reduced_df['burnh_t2'] + reduced_df['burng_t3'] + reduced_df['burna_t4'] 
reduced_df['burnout'] = reduced_df['burnout']/6
reduced_df

# Create an average column just for engagement 
reduced_df['engagement'] = reduced_df['engb_t1'] + reduced_df['engb_t3'] + reduced_df['engc_t3'] + reduced_df['engb_t4'] + reduced_df['engc_t4']
reduced_df['engagement'] = reduced_df['engagement']/5
reduced_df

# Create an average column just for performance
reduced_df['performance'] = reduced_df['perfc_t0'] + reduced_df['perfd_t0'] + reduced_df['perfa_t1'] + reduced_df['perfb_t1'] + reduced_df['perfc_t1'] + reduced_df['perfd_t1'] + reduced_df['perfa_t2'] + reduced_df['perfb_t2'] + reduced_df['perfc_t2'] + reduced_df['perfd_t2'] + reduced_df['perfa_t3'] + reduced_df['perfb_t3'] + reduced_df['perfc_t3'] + reduced_df['perfd_t3'] + reduced_df['perfa_t4'] + reduced_df['perfb_t4'] + reduced_df['perfc_t4'] + reduced_df['perfd_t4']
reduced_df['performance'] = reduced_df['performance']/18 
reduced_df

# Create an average column just for self-efficacy
reduced_df['self_efficacy'] = reduced_df['selfa_t1'] + reduced_df['selfe_t1'] + reduced_df['selff_t1'] + reduced_df['selfa_t2'] + reduced_df['selfd_t2'] + reduced_df['selfe_t2'] + reduced_df['selff_t2'] +reduced_df['selfg_t2'] + reduced_df['selfj_t2'] + reduced_df['selfa_t3'] + reduced_df['selfd_t3'] + reduced_df['selfe_t3'] + reduced_df['selff_t3'] + reduced_df['selfg_t3'] + reduced_df['selfj_t3'] + reduced_df['selfa_t4'] + reduced_df['selfd_t4'] + reduced_df['selfe_t4'] + reduced_df['selff_t4'] + reduced_df['selfg_t4'] + reduced_df['selfj_t4']/21
reduced_df['self_efficacy'] = reduced_df['self_efficacy']/18
reduced_df

# Create an average column for negative effects
reduced_df['negative_effects'] = reduced_df['negb_t0'] + reduced_df['negd_t0'] + reduced_df['negg_t0'] + reduced_df['negi_t0'] + reduced_df['negj_t0'] + reduced_df['negb_t1'] + reduced_df['negd_t1'] + reduced_df['nege_t1'] + reduced_df['negf_t1'] + reduced_df['negh_t1'] + reduced_df['negi_t1'] + reduced_df['negj_t1'] + reduced_df['negb_t2'] + reduced_df['negd_t2'] + reduced_df['nege_t2'] + reduced_df['negf_t2'] + reduced_df['negg_t2'] + reduced_df['negh_t2'] + reduced_df['negi_t2'] + reduced_df['negj_t2'] + reduced_df['negb_t3'] + reduced_df['negc_t3'] + reduced_df['negd_t3'] + reduced_df['nege_t3'] + reduced_df['negf_t3'] + reduced_df['negg_t3'] + reduced_df['negh_t3'] + reduced_df['negi_t3'] + reduced_df['negj_t3'] + reduced_df['nega_t4'] + reduced_df['negb_t4'] + reduced_df['negc_t4'] + reduced_df['negd_t4'] + reduced_df['nege_t4'] + reduced_df['negf_t4'] + reduced_df['negg_t4'] + reduced_df['negh_t4'] + reduced_df['negi_t4'] + reduced_df['negj_t4']
reduced_df['negative_effects'] = reduced_df['negative_effects']/39
reduced_df


"""
Cronbach's Alpha — Post Factor Analysis
========================================
Recalculating alpha on only the items that survived
the factor analysis filtering step.
"""

burn_filtered = [col for col in reduced_df.columns if col.startswith('burn') and col != 'burnout']
eng_filtered  = [col for col in reduced_df.columns if col.startswith('eng') and col != 'engagement']
perf_filtered = [col for col in reduced_df.columns if col.startswith('perf') and col != 'performance']
self_filtered = [col for col in reduced_df.columns if col.startswith('self') and col != 'self_efficacy']
neg_filtered  = [col for col in reduced_df.columns if col.startswith('neg') and col != 'negative_effects']

print(f"Burnout:           {len(burn_filtered)} items, Cronbach's α = {pg.cronbach_alpha(data=reduced_df[burn_filtered])[0]:.3f}")
print(f"Engagement:        {len(eng_filtered)} items, Cronbach's α = {pg.cronbach_alpha(data=reduced_df[eng_filtered])[0]:.3f}")
print(f"Performance:       {len(perf_filtered)} items, Cronbach's α = {pg.cronbach_alpha(data=reduced_df[perf_filtered])[0]:.3f}")
print(f"Self-Efficacy:     {len(self_filtered)} items, Cronbach's α = {pg.cronbach_alpha(data=reduced_df[self_filtered])[0]:.3f}")
print(f"Negative Effects:  {len(neg_filtered)} items, Cronbach's α = {pg.cronbach_alpha(data=reduced_df[neg_filtered])[0]:.3f}")


"""
Final Dataframe & Exploratory Visualisations
=============================================
"""

# Create the final data frame with the selected columns
final_data_frame = reduced_df[['self_efficacy', 'performance', 'engagement', 'burnout', 'negative_effects']]
final_data_frame 

# Create a boxplot for each column to identify outliers
def boxplot(column):
    sns.boxplot(data=final_data_frame,x=final_data_frame[f"{column}"])
    plt.title(f"Boxplot of {column}")
    plt.show()

# Generate boxplots for each column to identify outliers
boxplot('engagement')
boxplot('negative_effects')
boxplot('self_efficacy')
boxplot('burnout')
boxplot('performance')


"""
Correlation Analysis
====================
"""

correlation_matrix=final_data_frame.corr()

# Visualize the correlation matrix using a heatmap
plt.figure(figsize=(10, 8))  # Adjust figure size as needed
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')


"""
Path Analysis — Conditional Process Model
============================================
Model Structure:

    Self-Efficacy (W)
         |
         | moderates
         ▼
    Engagement (X) ——————————————————————> Burnout (Y)   [direct effect]
         |                                    ↑
         |                                    |
         ▼                                    |
    Performance (M) ————————————————————————> +           [indirect effect]
                        ↑
                        | moderates
                   Negative Effects (Z)

Paths being tested:
    1. Engagement → Burnout                          (direct effect, c')
    2. Engagement → Performance                      (path a, moderated by Self-Efficacy)
    3. Performance → Burnout                         (path b, moderated by Negative Effects)
    4. Indirect effect: Engagement → Performance → Burnout
       (conditional on Self-Efficacy AND Negative Effects)

Regressions:
    Eq1: Performance = f(Engagement, Self-Efficacy, Engagement*Self-Efficacy)
    Eq2: Burnout     = f(Engagement, Performance, Negative Effects, Performance*Negative Effects)
"""


"""
1. Variable Mapping
===================
"""

df = final_data_frame.copy()

X = "engagement"          # IV
M = "performance"         # Mediator
Y = "burnout"             # Outcome
W = "self_efficacy"       # Moderator of X → M
Z = "negative_effects"    # Moderator of M → Y


"""
2. Equation 1 — Engagement → Performance
==========================================
Tests path a and whether Self-Efficacy moderates it.
Performance = f(Engagement, Self-Efficacy, Engagement × Self-Efficacy)
"""

print("=" * 65)
print("EQUATION 1: Engagement → Performance")
print("  (moderated by Self-Efficacy)")
print("=" * 65)

df["X_W"] = df[X] * df[W]   # interaction term

eq1_vars = sm.add_constant(df[[X, W, "X_W"]])
eq1      = sm.OLS(df[M], eq1_vars).fit()

print(eq1.summary().tables[1])
print(f"\n  Interpretation:")
print(f"    Engagement coeff:              {eq1.params[X]:.4f}  (p = {eq1.pvalues[X]:.4f})")
print(f"    Self-Efficacy coeff:           {eq1.params[W]:.4f}  (p = {eq1.pvalues[W]:.4f})")
print(f"    Interaction (Eng × Self-Eff):  {eq1.params['X_W']:.4f}  (p = {eq1.pvalues['X_W']:.4f})")
if eq1.pvalues["X_W"] < 0.05:
    print(f"    ✓ Self-Efficacy DOES moderate the effect of Engagement on Performance")
else:
    print(f"    ✗ Self-Efficacy does NOT significantly moderate Engagement → Performance")


"""
3. Equation 2 — Engagement + Performance → Burnout
=====================================================
Tests direct effect (c'), path b, and whether Negative Effects
moderates path b.
Burnout = f(Engagement, Performance, Negative Effects, Performance × Negative Effects)
"""

print("\n" + "=" * 65)
print("EQUATION 2: Engagement + Performance → Burnout")
print("  (Performance → Burnout moderated by Negative Effects)")
print("=" * 65)

df["M_Z"] = df[M] * df[Z]   # interaction term

eq2_vars = sm.add_constant(df[[X, M, Z, "M_Z"]])
eq2      = sm.OLS(df[Y], eq2_vars).fit()

print(eq2.summary().tables[1])
print(f"\n  Interpretation:")
print(f"    Engagement → Burnout (direct, c'):  {eq2.params[X]:.4f}  (p = {eq2.pvalues[X]:.4f})")
print(f"    Performance coeff:                  {eq2.params[M]:.4f}  (p = {eq2.pvalues[M]:.4f})")
print(f"    Negative Effects coeff:             {eq2.params[Z]:.4f}  (p = {eq2.pvalues[Z]:.4f})")
print(f"    Interaction (Perf × Neg Eff):       {eq2.params['M_Z']:.4f}  (p = {eq2.pvalues['M_Z']:.4f})")
if eq2.pvalues["M_Z"] < 0.05:
    print(f"    ✓ Negative Effects DOES moderate Performance → Burnout")
else:
    print(f"    ✗ Negative Effects does NOT significantly moderate Performance → Burnout")


"""
4. Conditional Indirect Effects
================================
The indirect effect (a × b) is conditional on BOTH moderators,
so we calculate it at different combinations of W and Z
(typically at mean, +1 SD, -1 SD).
"""

print("\n" + "=" * 65)
print("CONDITIONAL INDIRECT EFFECTS")
print("  (at combinations of Self-Efficacy and Negative Effects)")
print("=" * 65)

# Coefficients from equations
a0 = eq1.params[X]          # base effect of Engagement on Performance
a1 = eq1.params["X_W"]      # how Self-Efficacy changes that effect
b0 = eq2.params[M]          # base effect of Performance on Burnout
b1 = eq2.params["M_Z"]      # how Negative Effects changes that effect

# Mean and SD of moderators
W_mean, W_sd = df[W].mean(), df[W].std()
Z_mean, Z_sd = df[Z].mean(), df[Z].std()

levels = {"Mean": 0, "+1 SD": 1, "-1 SD": -1}

print(f"\n  {'Self-Efficacy':<16} {'Neg Effects':<16} {'Path a':<12} {'Path b':<12} {'Indirect Effect':<16}")
print(f"  {'-'*16} {'-'*16} {'-'*12} {'-'*12} {'-'*16}")

conditional_ies = {}   # store for bootstrapping

for w_label, w_mult in levels.items():
    for z_label, z_mult in levels.items():
        w_val = W_mean + w_mult * W_sd
        z_val = Z_mean + z_mult * Z_sd

        # Conditional path a: a = a0 + a1 * W
        a_cond = a0 + a1 * w_val
        # Conditional path b: b = b0 + b1 * Z
        b_cond = b0 + b1 * z_val
        # Conditional indirect effect
        ie_cond = a_cond * b_cond

        conditional_ies[(w_label, z_label)] = {
            "w_val": w_val, "z_val": z_val,
            "a": a_cond, "b": b_cond, "ie": ie_cond
        }

        print(f"  {w_label:<16} {z_label:<16} {a_cond:<12.4f} {b_cond:<12.4f} {ie_cond:<16.4f}")


"""
5. Bootstrap Confidence Intervals for Conditional Indirect Effects
===================================================================
10,000 bootstrap iterations.
"""

print("\n" + "=" * 65)
print("BOOTSTRAP 95% CIs FOR CONDITIONAL INDIRECT EFFECTS")
print("  (10,000 iterations)")
print("=" * 65)

def bootstrap_conditional_ie(df, X, M, Y, W, Z, w_val, z_val, n_boot=10000):
    """
    Bootstrap the conditional indirect effect at specific
    values of the two moderators.
    """
    n = len(df)
    ie_boot = []

    for _ in range(n_boot):
        idx  = np.random.choice(n, size=n, replace=True)
        boot = df.iloc[idx].copy()
        boot["X_W"] = boot[X] * boot[W]
        boot["M_Z"] = boot[M] * boot[Z]

        # Equation 1
        eq1_b = sm.OLS(boot[M], sm.add_constant(boot[[X, W, "X_W"]])).fit()
        a_b   = eq1_b.params[X] + eq1_b.params["X_W"] * w_val

        # Equation 2
        eq2_b = sm.OLS(boot[Y], sm.add_constant(boot[[X, M, Z, "M_Z"]])).fit()
        b_b   = eq2_b.params[M] + eq2_b.params["M_Z"] * z_val

        ie_boot.append(a_b * b_b)

    return np.array(ie_boot)


# Run bootstrap for each combination
for (w_label, z_label), vals in conditional_ies.items():
    boot_samples = bootstrap_conditional_ie(
        df, X, M, Y, W, Z,
        w_val=vals["w_val"], z_val=vals["z_val"],
        n_boot=10000
    )
    ci_lo, ci_hi = np.percentile(boot_samples, [2.5, 97.5])
    sig = "✓ Sig" if (ci_lo > 0 or ci_hi < 0) else "✗ Not sig"

    print(f"\n  Self-Efficacy = {w_label}, Negative Effects = {z_label}")
    print(f"    Indirect effect: {vals['ie']:.4f}")
    print(f"    95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]  {sig}")


"""
6. Total Effect
===============
Engagement → Burnout (no mediator).
"""

print("\n" + "=" * 65)
print("TOTAL EFFECT: Engagement → Burnout (no mediator)")
print("=" * 65)

eq_total = sm.OLS(df[Y], sm.add_constant(df[X])).fit()
c_total  = eq_total.params[X]
print(f"\n  Total effect (c): {c_total:.4f}  (p = {eq_total.pvalues[X]:.4f})")
print(f"  Direct effect (c'): {eq2.params[X]:.4f}  (p = {eq2.pvalues[X]:.4f})")
print(f"\n  Note: The indirect effect varies by moderator levels,")
print(f"  so c - c' equals the indirect effect only at specific")
print(f"  moderator values (see conditional indirect effects above).")


"""
7. Model Summary
================
"""

print("\n" + "=" * 65)
print("MODEL SUMMARY")
print("=" * 65)
print(f"""
  DIRECT EFFECT
    Engagement → Burnout (c'):          {eq2.params[X]:.4f}  (p = {eq2.pvalues[X]:.4f})

  MEDIATION PATH
    Engagement → Performance (a):       {eq1.params[X]:.4f}  (p = {eq1.pvalues[X]:.4f})
    Performance → Burnout (b):          {eq2.params[M]:.4f}  (p = {eq2.pvalues[M]:.4f})

  MODERATION
    Self-Efficacy moderates a:          {eq1.params['X_W']:.4f}  (p = {eq1.pvalues['X_W']:.4f})
    Negative Effects moderates b:       {eq2.params['M_Z']:.4f}  (p = {eq2.pvalues['M_Z']:.4f})

  CONDITIONAL INDIRECT EFFECTS (see above for full CIs)
""")
for (w_label, z_label), vals in conditional_ies.items():
    print(f"    SE={w_label:<6}, NE={z_label:<6} → IE = {vals['ie']:.4f}")

print("\n" + "=" * 65)

