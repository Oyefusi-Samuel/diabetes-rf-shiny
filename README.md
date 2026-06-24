# Diabetes Risk Classification — R Shiny App

> **Dataset**: Pima Indians Diabetes (UCI / `mlbench`)  
> **Algorithm**: Random Forest Classification  
> **Deployed at**: https://\<your-username\>.shinyapps.io/diabetes-rf-shiny/

---

## What This App Does

An interactive R Shiny dashboard that:
- Explores the 768-patient Pima Indians Diabetes dataset
- Fits a Random Forest classifier with user-controlled hyperparameters
- Displays Confusion Matrix, ROC Curve, Variable Importance, and OOB Error curve
- Explains the full mathematical/statistical details of Random Forest

---

## Run Locally

### 1. Install R packages

```r
install.packages(c(
  "shiny", "shinydashboard", "shinycssloaders",
  "randomForest", "ggplot2", "pROC", "caret",
  "dplyr", "DT", "mlbench", "reshape2"
))
```

### 2. Run the app from GitHub

```r
shiny::runGitHub("diabetes-rf-shiny", "<your-github-username>")
```

Or clone and run locally:

```bash
git clone https://github.com/<your-username>/diabetes-rf-shiny.git
cd diabetes-rf-shiny
Rscript -e "shiny::runApp('.')"
```

---

## Deploy to shinyapps.io

### Step 1 — Create a free account
Go to https://www.shinyapps.io and sign up.

### Step 2 — Install rsconnect in R

```r
install.packages("rsconnect")
```

### Step 3 — Authorise your account

In RStudio → Tools → Global Options → Publishing → Connect, paste the token from
your shinyapps.io dashboard (Account → Tokens → Show).

Or via the console:

```r
library(rsconnect)
rsconnect::setAccountInfo(
  name   = "<your-shinyapps-username>",
  token  = "<token>",
  secret = "<secret>"
)
```

### Step 4 — Deploy

```r
rsconnect::deployApp(
  appDir  = "path/to/diabetes-rf-shiny",
  appName = "diabetes-rf-shiny"
)
```

The console will print the live URL — submit that on Canvas.

---

## Push to GitHub

```bash
cd diabetes-rf-shiny
git init
git add .
git commit -m "Initial commit: Diabetes RF Shiny app"
git remote add origin https://github.com/<your-username>/diabetes-rf-shiny.git
git push -u origin main
```

Make sure `app.R` and `README.md` are in the repo root.

---

## App Structure

```
diabetes-rf-shiny/
├── app.R        # Complete Shiny app (UI + Server)
└── README.md    # This file
```

The dataset is loaded directly from the `mlbench` R package — no CSV needed in the repo.

---

## Hyperparameters You Can Tune

| Sidebar Control | RF Parameter | Effect |
|---|---|---|
| Number of Trees | `ntree` (B) | More trees → lower variance; watch OOB curve flatten |
| Features per Split | `mtry` (m) | Lower → more decorrelation between trees |
| Training Split % | — | Controls train/test ratio |
| Min Node Size | `nodesize` | Larger → regularisation (shallower trees) |

---

## Algorithm Reference

Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.  
Liaw, A., & Wiener, M. (2002). Classification and Regression by randomForest. *R News*, 2(3), 18–22.
