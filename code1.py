"""
=======================================================================
THE GREENWASHING GAP: Corporate Sustainability Claims vs. Environmental Reality
Team Blue — BSAN 775, Wichita State University, Spring 2026
=======================================================================

       - pone_0316287_s001.xlsx
       - company_esg_financial_dataset.csv
  
"""

# ── 0. IMPORTS ────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("TkAgg")  # makes charts pop up in VS Code
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings, os

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

COLORS = {
    "primary":   "#4C72B0",
    "secondary": "#DD8452",
    "accent":    "#55A868",
    "danger":    "#C44E52",
    "purple":    "#8172B2",
    "neutral":   "#4A4A4A",
}
INDUSTRY_PALETTE = [
    "#4C72B0","#DD8452","#55A868","#C44E52",
    "#8172B2","#937860","#DA8BC3","#8C8C8C","#CCB974",
]
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})

COLUMN_LABELS = {
    "FS":      "Firm Size",
    "SRLS":    "Sustainability Report Length Score",
    "SRSL/LS": "Sustainability Report Score / Listing Score",
    "IISR":    "Institutional Investor Sustainability Ratio",
    "TCTTE":   "Total Carbon to Total Emissions",
    "TATR":    "Total Assets Turnover Ratio",
    "TAGR":    "Total Asset Growth Rate",
    "ROE":     "Return on Equity",
    "FC":      "Financial Constraints",
    "ZS":      "Altman Z-Score",
    "ASR":     "Annual Sustainability Report",
    "MER":     "Media Environmental Rating",
    "DT":      "Disclosure Transparency",
    "FI":      "Financial Independence",
    "MA":      "Market Attention",
    "ER":      "Environmental Rating (ESG Claim)",
    "EPI":     "Environmental Performance Index",
    "CPI":     "Carbon Performance Index",
    "BC":      "Board Characteristics",
    "GWI":     "Greenwashing Index (Dependent Variable)",
}


# ═══════════════════════════════════════════════════════════════════════
# SECTION 1 — DATA LOADING & CLEANING
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  SECTION 1: DATA LOADING & CLEANING")
print("="*60)

df_fg = pd.read_excel("/Users/soniyaa/Desktop/Greenwashing_project/pone.0316287.s001.xlsx", header=2)
df_fg = df_fg.dropna()

df_fg["GW_Flag"] = (df_fg["GWI"] > 0).astype(int)
pct_gw = df_fg["GW_Flag"].mean() * 100

print(f"[Figshare] Rows: {len(df_fg):,}  |  Columns: {df_fg.shape[1]}")
print(f"  GWI range : {df_fg['GWI'].min():.3f} to {df_fg['GWI'].max():.3f}")
print(f"  GWI mean  : {df_fg['GWI'].mean():.3f}  std: {df_fg['GWI'].std():.3f}")
print(f"  Firms with GWI > 0 (greenwashing risk): {pct_gw:.1f}%")

df_csv = pd.read_csv("/Users/soniyaa/Desktop/Greenwashing_project/company_esg_financial_dataset.csv")
df_csv["GrowthRate"] = df_csv["GrowthRate"].fillna(df_csv["GrowthRate"].median())
df_csv["ESG_norm"]  = (df_csv["ESG_Environmental"] - df_csv["ESG_Environmental"].min()) / \
                      (df_csv["ESG_Environmental"].max() - df_csv["ESG_Environmental"].min())
df_csv["Emit_norm"] = (df_csv["CarbonEmissions"] - df_csv["CarbonEmissions"].min()) / \
                      (df_csv["CarbonEmissions"].max() - df_csv["CarbonEmissions"].min())
df_csv["GW_Gap"] = df_csv["Emit_norm"] - (1 - df_csv["ESG_norm"])

print(f"\n[Kaggle CSV] Rows: {len(df_csv):,}  |  Companies: {df_csv['CompanyID'].nunique()}")
print(f"  Years: {df_csv['Year'].min()} to {df_csv['Year'].max()}")


# ═══════════════════════════════════════════════════════════════════════
# SECTION 2 — DESCRIPTIVE STATISTICS
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  SECTION 2: DESCRIPTIVE STATISTICS")
print("="*60)

key_vars = ["ER", "EPI", "CPI", "MER", "ROE", "GWI"]
desc = df_fg[key_vars].describe().T
desc.columns = ["N","Mean","Std","Min","25%","50%","75%","Max"]
desc["N"] = desc["N"].astype(int)
print("\nFigshare Key Variables:")
print(desc.round(4).to_string())

desc.round(4).to_csv("outputs/table1_descriptive_stats.csv")
df_fg[key_vars].round(4).to_csv("outputs/figshare_clean_for_SPSS.csv", index=False)
df_csv.to_csv("outputs/kaggle_clean_for_SPSS.csv", index=False)
print("\n  Descriptive stats  → outputs/table1_descriptive_stats.csv")
print("  SPSS-ready data    → outputs/figshare_clean_for_SPSS.csv")


# ═══════════════════════════════════════════════════════════════════════
# SECTION 3 — VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  SECTION 3: VISUALISATIONS")
print("="*60)

# Fig 1: GWI Distribution
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(df_fg["GWI"], bins=60, color=COLORS["primary"], edgecolor="white", alpha=0.85)
ax.axvline(0, color=COLORS["danger"], lw=2, linestyle="--", label="GWI = 0 threshold")
ax.axvline(df_fg["GWI"].mean(), color=COLORS["secondary"], lw=2,
           label=f"Mean = {df_fg['GWI'].mean():.3f}")
ax.set_xlabel("Greenwashing Index (GWI)", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.set_title("Fig 1 — Distribution of Greenwashing Index (GWI)\nn = 4,584 firm-year observations", fontsize=13)
ax.legend(fontsize=10)
ax.annotate(f"{pct_gw:.1f}% of firms\nhave GWI > 0",
            xy=(1.5, ax.get_ylim()[1]*0.7), fontsize=10, color=COLORS["danger"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF0F0", edgecolor=COLORS["danger"]))
plt.tight_layout()
plt.savefig("outputs/fig1_gwi_distribution.png")
plt.show()
plt.close()
print("  Fig 1 saved — GWI distribution")

# Fig 2: Correlation Heatmap
fig, ax = plt.subplots(figsize=(10, 8))
corr = df_fg[key_vars].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
labels = [COLUMN_LABELS.get(c, c) for c in key_vars]
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, ax=ax,
            xticklabels=labels, yticklabels=labels,
            linewidths=0.5, cbar_kws={"shrink": 0.8})
ax.set_title("Fig 2 — Correlation Matrix: Key ESG & Greenwashing Variables", fontsize=13, pad=12)
plt.xticks(rotation=30, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.savefig("outputs/fig2_correlation_heatmap.png")
plt.show()
plt.close()
print("  Fig 2 saved — correlation heatmap")

# Fig 3: ER vs GWI Scatter
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.scatter(df_fg["ER"], df_fg["GWI"], alpha=0.15, s=12,
           color=COLORS["primary"], rasterized=True)
m, b, r, p, se = stats.linregress(df_fg["ER"], df_fg["GWI"])
x_line = np.linspace(df_fg["ER"].min(), df_fg["ER"].max(), 200)
ax.plot(x_line, m*x_line + b, color=COLORS["danger"], lw=2.5,
        label=f"Trend  r = {r:.3f}  p = {p:.3f}")
ax.axhline(0, color="grey", lw=1, linestyle="--", alpha=0.6)
ax.set_xlabel("Environmental Rating — ER (ESG Claim Intensity)", fontsize=12)
ax.set_ylabel("Greenwashing Index (GWI)", fontsize=12)
ax.set_title("Fig 3 — Environmental Rating vs. Greenwashing Index", fontsize=12)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig("outputs/fig3_ER_vs_GWI_scatter.png")
plt.show()
plt.close()
print("  Fig 3 saved — ER vs GWI scatter")

# Fig 4: CPI & MER vs GWI
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, xcol, label, color in zip(
    axes,
    ["CPI", "MER"],
    ["Carbon Performance Index", "Media Environmental Rating"],
    [COLORS["accent"], COLORS["purple"]],
):
    ax.scatter(df_fg[xcol], df_fg["GWI"], alpha=0.15, s=10, color=color, rasterized=True)
    m2, b2, r2, p2, _ = stats.linregress(df_fg[xcol], df_fg["GWI"])
    x2 = np.linspace(df_fg[xcol].min(), df_fg[xcol].max(), 200)
    ax.plot(x2, m2*x2 + b2, color=COLORS["danger"], lw=2.5,
            label=f"r = {r2:.3f}  (p {'< 0.001' if p2 < 0.001 else f'= {p2:.3f}'})")
    ax.axhline(0, color="grey", lw=1, linestyle="--", alpha=0.6)
    ax.set_xlabel(label, fontsize=11)
    ax.set_ylabel("Greenwashing Index (GWI)", fontsize=11)
    ax.set_title(f"{'Fig 4a' if xcol=='CPI' else 'Fig 4b'} — {label} vs GWI", fontsize=11)
    ax.legend(fontsize=9)
fig.suptitle("Fig 4 — Key Predictors vs. Greenwashing Index", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("outputs/fig4_CPI_MER_vs_GWI.png")
plt.show()
plt.close()
print("  Fig 4 saved — CPI & MER vs GWI")

# Fig 5: Industry ESG vs Carbon Emissions
industry_avg = (df_csv.groupby("Industry")[["ESG_Environmental","CarbonEmissions"]]
                      .mean().reset_index().sort_values("CarbonEmissions", ascending=False))
fig, ax1 = plt.subplots(figsize=(11, 6))
x = np.arange(len(industry_avg))
ax1.bar(x, industry_avg["CarbonEmissions"],
        color=INDUSTRY_PALETTE[:len(x)], alpha=0.85, width=0.5, label="Avg Carbon Emissions")
ax1.set_ylabel("Average Carbon Emissions", fontsize=12)
ax1.set_xticks(x)
ax1.set_xticklabels(industry_avg["Industry"], rotation=30, ha="right", fontsize=10)
ax2 = ax1.twinx()
ax2.plot(x, industry_avg["ESG_Environmental"], "D--",
         color=COLORS["danger"], lw=2.5, markersize=8, label="Avg ESG Environmental Score")
ax2.set_ylabel("Average ESG Environmental Score", fontsize=12, color=COLORS["danger"])
ax2.tick_params(axis="y", colors=COLORS["danger"])
ax1.set_title("Fig 5 — Industry Carbon Emissions vs. ESG Score\n"
              "High ESG scores don't always mean low emissions", fontsize=12)
lines1, l1 = ax1.get_legend_handles_labels()
lines2, l2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, l1 + l2, fontsize=10, loc="upper right")
plt.tight_layout()
plt.savefig("outputs/fig5_industry_ESG_vs_emissions.png")
plt.show()
plt.close()
print("  Fig 5 saved — industry ESG vs emissions")

# Fig 6: GW Gap trend over time
yearly_gap = df_csv.groupby("Year")["GW_Gap"].mean().reset_index()
fig, ax = plt.subplots(figsize=(10, 5))
ax.fill_between(yearly_gap["Year"], yearly_gap["GW_Gap"], color=COLORS["danger"], alpha=0.2)
ax.plot(yearly_gap["Year"], yearly_gap["GW_Gap"],
        "o-", color=COLORS["danger"], lw=2.5, markersize=7)
ax.axhline(0, color="grey", lw=1.5, linestyle="--", alpha=0.7)
ax.set_xlabel("Year", fontsize=12)
ax.set_ylabel("Average Greenwashing Gap Score", fontsize=12)
ax.set_title("Fig 6 — Greenwashing Gap Trend Over Time\n"
             "Positive = companies emit more than ESG score implies", fontsize=12)
for _, row in yearly_gap.iterrows():
    ax.annotate(f"{row['GW_Gap']:.3f}", (row["Year"], row["GW_Gap"]),
                textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
plt.tight_layout()
plt.savefig("outputs/fig6_greenwashing_gap_trend.png")
plt.show()
plt.close()
print("  Fig 6 saved — gap trend over time")

# Fig 7: GW Gap by Industry (box plot)
fig, ax = plt.subplots(figsize=(12, 6))
order = (df_csv.groupby("Industry")["GW_Gap"].median()
               .sort_values(ascending=False).index.tolist())
sns.boxplot(data=df_csv, x="Industry", y="GW_Gap", order=order,
            palette=INDUSTRY_PALETTE[:len(order)], ax=ax,
            flierprops=dict(marker=".", markersize=3, alpha=0.3))
ax.axhline(0, color=COLORS["danger"], lw=1.5, linestyle="--", label="Zero line")
ax.set_xlabel("Industry", fontsize=12)
ax.set_ylabel("Greenwashing Gap Score", fontsize=12)
ax.set_title("Fig 7 — Greenwashing Gap Distribution by Industry", fontsize=12)
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig("outputs/fig7_gap_by_industry_boxplot.png")
plt.show()
plt.close()
print("  Fig 7 saved — gap by industry boxplot")


# ═══════════════════════════════════════════════════════════════════════
# SECTION 4 — LINEAR REGRESSION (PRIMARY ANALYSIS)
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  SECTION 4: LINEAR REGRESSION")
print("="*60)

# Model 1: Bivariate
X1 = sm.add_constant(df_fg[["ER"]])
model1 = sm.OLS(df_fg["GWI"], X1).fit()

# Model 2: Full model
predictors = ["ER", "EPI", "CPI", "MER", "ROE", "BC", "FS"]
X2 = sm.add_constant(df_fg[predictors])
model2 = sm.OLS(df_fg["GWI"], X2).fit()

# Model 3: Significant predictors only
sig_preds = [p for p in predictors if model2.pvalues.get(p, 1) < 0.05]
X3 = sm.add_constant(df_fg[sig_preds])
model3 = sm.OLS(df_fg["GWI"], X3).fit()

print(f"\nModel 1 — Bivariate (ER → GWI)")
print(f"  R² = {model1.rsquared:.4f}  |  F = {model1.fvalue:.3f}  |  p = {model1.f_pvalue:.4f}")
print(f"  ER: β = {model1.params['ER']:.4f}  p = {model1.pvalues['ER']:.4f}")

print(f"\nModel 2 — Full Model")
print(f"  R² = {model2.rsquared:.4f}  |  Adj.R² = {model2.rsquared_adj:.4f}")
print(f"  F = {model2.fvalue:.3f}  |  p = {model2.f_pvalue:.6f}")
for var in ["const"] + predictors:
    sig = "***" if model2.pvalues[var] < 0.001 else \
          "**"  if model2.pvalues[var] < 0.01  else \
          "*"   if model2.pvalues[var] < 0.05  else ""
    print(f"    {var:<10} β={model2.params[var]:>8.4f}  p={model2.pvalues[var]:.4f}  {sig}")

print(f"\nModel 3 — Significant Predictors: {sig_preds}")
print(f"  R² = {model3.rsquared:.4f}  |  Adj.R² = {model3.rsquared_adj:.4f}")

# VIF
print(f"\nVariance Inflation Factors (Model 2):")
vif_data = pd.DataFrame({
    "Variable": predictors,
    "VIF": [variance_inflation_factor(df_fg[predictors].values, i)
            for i in range(len(predictors))]
})
print(vif_data.to_string(index=False))
if (vif_data["VIF"] > 10).any():
    print("  ⚠  High VIF detected — check for multicollinearity")
else:
    print("  ✓  No multicollinearity issues (all VIF < 10)")

# Save regression table
reg_rows = []
for var in ["const"] + predictors:
    sig = "***" if model2.pvalues[var] < 0.001 else \
          "**"  if model2.pvalues[var] < 0.01  else \
          "*"   if model2.pvalues[var] < 0.05  else ""
    reg_rows.append({
        "Variable": COLUMN_LABELS.get(var, var),
        "Code": var,
        "β (Model1 Bivariate)": round(model1.params.get(var, np.nan), 4),
        "p (Model1)": round(model1.pvalues.get(var, np.nan), 4),
        "β (Model2 Full)": round(model2.params[var], 4),
        "SE": round(model2.bse[var], 4),
        "t": round(model2.tvalues[var], 4),
        "p (Model2)": round(model2.pvalues[var], 4),
        "Significance": sig,
    })
pd.DataFrame(reg_rows).to_csv("outputs/table2_regression_results.csv", index=False)
print("\n  Regression table → outputs/table2_regression_results.csv")


# ═══════════════════════════════════════════════════════════════════════
# SECTION 5 — REGRESSION DIAGNOSTIC PLOTS
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  SECTION 5: REGRESSION DIAGNOSTICS")
print("="*60)

fitted    = model2.fittedvalues
residuals = model2.resid
std_resid = (residuals - residuals.mean()) / residuals.std()

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("Fig 8 — Regression Diagnostic Plots (Model 2)", fontsize=14, y=1.01)

axes[0,0].scatter(fitted, residuals, alpha=0.2, s=8, color=COLORS["primary"], rasterized=True)
axes[0,0].axhline(0, color=COLORS["danger"], lw=1.5, linestyle="--")
axes[0,0].set_xlabel("Fitted values"); axes[0,0].set_ylabel("Residuals")
axes[0,0].set_title("(a) Residuals vs. Fitted")

sm.qqplot(residuals, line="s", ax=axes[0,1], alpha=0.3, markersize=3)
axes[0,1].set_title("(b) Normal Q-Q Plot")

axes[1,0].scatter(fitted, np.sqrt(np.abs(std_resid)),
                  alpha=0.2, s=8, color=COLORS["accent"], rasterized=True)
axes[1,0].set_xlabel("Fitted values"); axes[1,0].set_ylabel("√|Std. Residuals|")
axes[1,0].set_title("(c) Scale-Location")

axes[1,1].hist(residuals, bins=60, color=COLORS["purple"], edgecolor="white", alpha=0.8)
axes[1,1].set_xlabel("Residuals"); axes[1,1].set_ylabel("Frequency")
axes[1,1].set_title("(d) Residual Distribution")

plt.tight_layout()
plt.savefig("outputs/fig8_regression_diagnostics.png")
plt.show()
plt.close()

stat_sw, p_sw = stats.shapiro(residuals.sample(min(5000, len(residuals)), random_state=42))
print(f"  Shapiro-Wilk: W = {stat_sw:.4f}  p = {p_sw:.4f}")
if p_sw < 0.05:
    print("  ⚠  Residuals non-normal — common with large n; results still valid.")
else:
    print("  ✓  Residuals approximately normal.")
print("  Fig 8 saved — regression diagnostics")


# ═══════════════════════════════════════════════════════════════════════
# SECTION 6 — SUPPORTING ANALYSIS
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  SECTION 6: SUPPORTING ANALYSIS")
print("="*60)

# Fig 9: ESG vs Emissions scatter by industry
fig, ax = plt.subplots(figsize=(10, 6))
for i, ind in enumerate(df_csv["Industry"].unique()):
    sub = df_csv[df_csv["Industry"] == ind]
    ax.scatter(sub["ESG_Environmental"], sub["CarbonEmissions"],
               alpha=0.15, s=10, color=INDUSTRY_PALETTE[i], rasterized=True,
               label=ind)
m9, b9, r9, p9, _ = stats.linregress(df_csv["ESG_Environmental"], df_csv["CarbonEmissions"])
x9 = np.linspace(df_csv["ESG_Environmental"].min(), df_csv["ESG_Environmental"].max(), 200)
ax.plot(x9, m9*x9 + b9, color=COLORS["danger"], lw=2.5,
        label=f"Overall trend  r = {r9:.3f}")
ax.legend(fontsize=8, ncol=2)
ax.set_xlabel("ESG Environmental Score (self-reported)", fontsize=12)
ax.set_ylabel("Carbon Emissions", fontsize=12)
ax.set_title("Fig 9 — ESG Score vs. Carbon Emissions by Industry", fontsize=12)
plt.tight_layout()
plt.savefig("outputs/fig9_ESG_vs_emissions_scatter.png")
plt.show()
plt.close()
print("  Fig 9 saved — ESG vs emissions by industry")

# Industry summary table
ind_summary = df_csv.groupby("Industry").agg(
    N=("CompanyID","nunique"),
    Avg_ESG_Environmental=("ESG_Environmental","mean"),
    Avg_Carbon_Emissions=("CarbonEmissions","mean"),
    Avg_GW_Gap=("GW_Gap","mean"),
    Pct_Greenwashing=("GW_Gap", lambda x: (x > 0).mean() * 100),
).round(3).sort_values("Avg_GW_Gap", ascending=False)
ind_summary.to_csv("outputs/table3_industry_summary.csv")
print("  Industry table saved → outputs/table3_industry_summary.csv")
print(f"\n{ind_summary.to_string()}")


# ═══════════════════════════════════════════════════════════════════════
# SECTION 7 — SUMMARY
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  SECTION 7: KEY FINDINGS")
print("="*60)

def sig_label(pval): return "significant" if pval < 0.05 else "NOT significant"

print(f"""
  FINDING 1 — Greenwashing Prevalence
    {pct_gw:.1f}% of firm-year observations show GWI > 0 (active greenwashing risk).

  FINDING 2 — Environmental Rating (ER) → GWI
    Relationship is {sig_label(model2.pvalues['ER'])}
    β = {model2.params['ER']:.4f}  (p = {model2.pvalues['ER']:.4f})

  FINDING 3 — Carbon Performance Index (CPI) → GWI
    Relationship is {sig_label(model2.pvalues['CPI'])}
    β = {model2.params['CPI']:.4f}  (p = {model2.pvalues['CPI']:.4f})

  FINDING 4 — Media Environmental Rating (MER) → GWI
    Relationship is {sig_label(model2.pvalues['MER'])}
    β = {model2.params['MER']:.4f}  (p = {model2.pvalues['MER']:.4f})

  FINDING 5 — Model Fit (Full Model)
    R² = {model2.rsquared:.4f}  |  Adj. R² = {model2.rsquared_adj:.4f}
    F = {model2.fvalue:.2f}  |  p = {model2.f_pvalue:.6f}
""")

print("="*60)
print("  ALL OUTPUTS SAVED TO: ./outputs/")
print("="*60)
print("""
  CHARTS (9 figures):
    fig1_gwi_distribution.png
    fig2_correlation_heatmap.png
    fig3_ER_vs_GWI_scatter.png
    fig4_CPI_MER_vs_GWI.png
    fig5_industry_ESG_vs_emissions.png
    fig6_greenwashing_gap_trend.png
    fig7_gap_by_industry_boxplot.png
    fig8_regression_diagnostics.png
    fig9_ESG_vs_emissions_scatter.png

  TABLES (import to SPSS or Word):
    table1_descriptive_stats.csv
    table2_regression_results.csv
    table3_industry_summary.csv

  SPSS-READY DATA:
    figshare_clean_for_SPSS.csv
    kaggle_clean_for_SPSS.csv
""")