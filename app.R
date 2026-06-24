# ============================================================
#  Diabetes Risk Classification with Random Forest
#  R Shiny Application – Case Study 3
#  Dataset : Pima Indians Diabetes (UCI / mlbench)
#  Author  : Samuel Oyefusi
# ============================================================

# ── Package loading ──────────────────────────────────────────
pkgs <- c("shiny","shinydashboard","shinycssloaders",
          "randomForest","ggplot2","pROC","caret",
          "dplyr","DT","mlbench","reshape2")
invisible(lapply(pkgs, library, character.only = TRUE))

# ── Data preparation ─────────────────────────────────────────
data("PimaIndiansDiabetes", package = "mlbench")
df <- PimaIndiansDiabetes

# Replace biologically impossible zeros with column median
zero_cols <- c("glucose","pressure","triceps","insulin","mass")
df[zero_cols] <- lapply(df[zero_cols], function(x) {
  x[x == 0] <- NA
  x[is.na(x)] <- median(x, na.rm = TRUE)
  x
})

feature_names <- setdiff(names(df), "diabetes")

# ── UI ───────────────────────────────────────────────────────
ui <- dashboardPage(
  skin = "blue",
  
  dashboardHeader(title = "Diabetes RF Classifier"),
  
  dashboardSidebar(
    sidebarMenu(
      menuItem("Overview",          tabName = "overview",   icon = icon("home")),
      menuItem("Data Explorer",     tabName = "eda",        icon = icon("table")),
      menuItem("Model & Results",   tabName = "model",      icon = icon("chart-line")),
      menuItem("Algorithm Details", tabName = "algorithm",  icon = icon("book"))
    ),
    hr(),
    tags$div(style = "padding: 0 15px;",
             tags$h4("Model Parameters",
                     style = "color:#ecf0f1; margin-bottom:12px;"),
             sliderInput("ntree",    "Number of Trees (B)",
                         min = 50, max = 500, value = 100, step = 50),
             sliderInput("mtry",     "Features per Split (mtry)",
                         min = 1,  max = 8,   value = 3),
             sliderInput("split",    "Training Split (%)",
                         min = 60, max = 90,  value = 80),
             sliderInput("nodesize", "Min Node Size",
                         min = 1,  max = 20,  value = 5),
             hr(),
             actionButton("train", "Train Model",
                          icon  = icon("play"),
                          class = "btn-success btn-block",
                          style = "font-weight:bold; font-size:15px;")
    )
  ),
  
  dashboardBody(
    
    # ── global CSS tweaks ────────────────────────────────────
    tags$head(tags$style(HTML("
      .content-wrapper { background-color: #f4f6f9; }
      .box             { border-radius: 8px; }
      .info-box        { border-radius: 8px; }
      .value-box       { border-radius: 8px; }
    "))),
    
    tabItems(
      
      # ════════════════════════════════════════════════════════
      # TAB 1 – OVERVIEW
      # ════════════════════════════════════════════════════════
      tabItem(tabName = "overview",
              
              fluidRow(
                box(width = 12, status = "primary", solidHeader = TRUE,
                    title = "Project Overview",
                    h3("Diabetes Classification Using Random Forest"),
                    p("This application applies the ", strong("Random Forest"),
                      " ensemble learning algorithm to the ",
                      strong("Pima Indians Diabetes Dataset"),
                      " (UCI Machine Learning Repository / R package ", em("mlbench"), ")
               to predict whether a female patient of Pima Indian heritage is diabetic."),
                    hr(),
                    h4("Why this topic?"),
                    p("Diabetes affects over 537 million adults worldwide (IDF, 2021).
               Early, accurate prediction from routine clinical measurements enables
               timely interventions and is a canonical benchmark for ML in healthcare.
               The Pima dataset is especially important because Type 2 diabetes is
               disproportionately prevalent in Indigenous communities, making
               predictive modelling a high-impact, socially meaningful task."),
                    hr(),
                    h4("Dataset at a Glance"),
                    tags$ul(
                      tags$li("768 female patients, Pima Indian heritage, age ≥ 21"),
                      tags$li("8 numeric clinical features (glucose, BMI, insulin, age, etc.)"),
                      tags$li("Binary outcome: diabetic (pos) vs. non-diabetic (neg)"),
                      tags$li("Missing values encoded as biological zeros → imputed with column median")
                    ),
                    hr(),
                    h4("How to Use This App"),
                    tags$ol(
                      tags$li("Explore class balance and feature distributions on this tab."),
                      tags$li("Use the Data Explorer tab to view the raw table and scatter/box plots."),
                      tags$li("Adjust the four model parameters in the sidebar."),
                      tags$li("Click Train Model — results appear in Model & Results."),
                      tags$li("Read the full algorithm explanation in the Algorithm Details tab.")
                    )
                )
              ),
              
              fluidRow(
                infoBoxOutput("boxNRows"),
                infoBoxOutput("boxNFeat"),
                infoBoxOutput("boxPrevalence")
              ),
              
              fluidRow(
                box(width = 5, title = "Class Distribution",
                    status = "info", solidHeader = TRUE,
                    plotOutput("classPlot", height = "260px")),
                box(width = 7, title = "Feature Distribution by Outcome",
                    status = "info", solidHeader = TRUE,
                    selectInput("featSel", "Select Feature:",
                                choices = feature_names, selected = "glucose"),
                    plotOutput("featHist", height = "215px"))
              )
      ),
      
      # ════════════════════════════════════════════════════════
      # TAB 2 – DATA EXPLORER
      # ════════════════════════════════════════════════════════
      tabItem(tabName = "eda",
              
              fluidRow(
                box(width = 12, title = "Full Dataset",
                    status = "primary", solidHeader = TRUE,
                    DTOutput("dataTable"))
              ),
              
              fluidRow(
                box(width = 6, title = "Boxplot by Outcome",
                    status = "warning", solidHeader = TRUE,
                    selectInput("boxFeat", "Feature:",
                                choices = feature_names, selected = "glucose"),
                    plotOutput("boxPlot", height = "300px")),
                
                box(width = 6, title = "Scatter Plot",
                    status = "warning", solidHeader = TRUE,
                    fluidRow(
                      column(6, selectInput("scatX", "X-axis:",
                                            choices = feature_names, selected = "glucose")),
                      column(6, selectInput("scatY", "Y-axis:",
                                            choices = feature_names, selected = "mass"))
                    ),
                    plotOutput("scatPlot", height = "265px"))
              ),
              
              fluidRow(
                box(width = 12, title = "Correlation Heatmap (Numeric Features)",
                    status = "success", solidHeader = TRUE,
                    plotOutput("corrPlot", height = "420px"))
              )
      ),
      
      # ════════════════════════════════════════════════════════
      # TAB 3 – MODEL & RESULTS
      # ════════════════════════════════════════════════════════
      tabItem(tabName = "model",
              
              fluidRow(
                valueBoxOutput("vbAcc",   width = 4),
                valueBoxOutput("vbAUC",   width = 4),
                valueBoxOutput("vbKappa", width = 4)
              ),
              
              fluidRow(
                box(width = 6, title = "Confusion Matrix",
                    status = "primary", solidHeader = TRUE,
                    withSpinner(plotOutput("confMat",  height = "340px"), color = "#2980b9")),
                box(width = 6, title = "ROC Curve",
                    status = "primary", solidHeader = TRUE,
                    withSpinner(plotOutput("rocPlot",  height = "340px"), color = "#2980b9"))
              ),
              
              fluidRow(
                box(width = 6, title = "Variable Importance (Mean Decrease Gini)",
                    status = "success", solidHeader = TRUE,
                    withSpinner(plotOutput("varImp",   height = "340px"), color = "#27ae60")),
                box(width = 6, title = "OOB Error vs Number of Trees",
                    status = "success", solidHeader = TRUE,
                    withSpinner(plotOutput("oobPlot",  height = "340px"), color = "#27ae60"))
              ),
              
              fluidRow(
                box(width = 12, title = "Model Summary (OOB Confusion Matrix)",
                    status = "info", solidHeader = TRUE, collapsible = TRUE, collapsed = TRUE,
                    verbatimTextOutput("rfSummary"))
              )
      ),
      
      # ════════════════════════════════════════════════════════
      # TAB 4 – ALGORITHM
      # ════════════════════════════════════════════════════════
      tabItem(tabName = "algorithm",
              
              fluidRow(
                box(width = 12, status = "info", solidHeader = TRUE,
                    title = "Random Forest — Mathematical & Statistical Details",
                    
                    # 1. Decision tree
                    h3("1. Building Block: Decision Trees"),
                    p("A Classification and Regression Tree (CART) recursively partitions the
               feature space by finding the split \\((j^*, s^*)\\) that minimises the
               weighted Gini impurity of the two child nodes:"),
                    withMathJax(
                      "$$\\min_{j,\\,s}\\;
               \\left[
                 \\frac{|R_L|}{|R|} G(R_L) + \\frac{|R_R|}{|R|} G(R_R)
               \\right]$$"
                    ),
                    p("where the Gini index for a node \\(R\\) with \\(K\\) classes is:"),
                    withMathJax("$$G(R) = \\sum_{k=1}^{K} \\hat{p}_k\\,(1 - \\hat{p}_k)$$"),
                    p("\\(\\hat{p}_k\\) is the proportion of class \\(k\\) samples in \\(R\\).
               A pure node (all one class) has \\(G = 0\\)."),
                    
                    # 2. Ensemble via bagging
                    h3("2. Ensemble Learning via Bootstrap Aggregation (Bagging)"),
                    p("For \\(b = 1, \\ldots, B\\):"),
                    tags$ol(
                      tags$li(strong("Bootstrap:"),
                              " Draw a sample \\(\\mathcal{Z}^{*b}\\) of size \\(n\\)
                         with replacement from the training set."),
                      tags$li(strong("Grow tree:"),
                              " Fit a full (unpruned) decision tree \\(T_b\\) on \\(\\mathcal{Z}^{*b}\\),
                         selecting only \\(m\\) randomly chosen features at each node split."),
                      tags$li(strong("Predict:"),
                              " Aggregate all \\(B\\) trees by majority vote:")
                    ),
                    withMathJax(
                      "$$\\hat{y} =
               \\underset{k}{\\operatorname{argmax}}
               \\sum_{b=1}^{B} \\mathbf{1}\\!\\left[T_b(x) = k\\right]$$"
                    ),
                    
                    # 3. OOB
                    h3("3. Out-of-Bag (OOB) Error Estimate"),
                    p("Each bootstrap sample leaves out approximately 36.8% of observations
               (Poisson limit as \\(n \\to \\infty\\)).
               These out-of-bag samples are used to form an unbiased error estimate
               without a separate validation set:"),
                    withMathJax(
                      "$$\\widehat{\\text{Err}}_{\\text{OOB}} =
               \\frac{1}{n}\\sum_{i=1}^{n}
               \\mathbf{1}\\!\\left[y_i \\neq \\hat{y}_i^{\\text{OOB}}\\right],
               \\quad
               \\hat{y}_i^{\\text{OOB}} =
               \\underset{k}{\\operatorname{argmax}}
               \\sum_{b:\\, i\\,\\notin\\,\\mathcal{Z}^{*b}} \\mathbf{1}\\!\\left[T_b(x_i) = k\\right]$$"
                    ),
                    
                    # 4. Variable importance
                    h3("4. Variable Importance (Mean Decrease in Gini)"),
                    p("For feature \\(j\\), sum the Gini decrease over every split on \\(j\\),
               averaged across all trees:"),
                    withMathJax(
                      "$$\\text{MDG}(j) =
               \\frac{1}{B}\\sum_{b=1}^{B}
               \\sum_{\\substack{t \\in T_b \\\\ v(t)=j}}
               p(t)\\,\\Delta G(t)$$"
                    ),
                    p("where \\(p(t) = |R_t|/n\\) is the fraction of samples reaching node \\(t\\),
               and \\(\\Delta G(t) = G(R_t) - \\frac{|R_L|}{|R_t|}G(R_L) -
               \\frac{|R_R|}{|R_t|}G(R_R)\\) is the impurity reduction at \\(t\\)."),
                    
                    # 5. Hyperparameter table
                    h3("5. Key Hyperparameters"),
                    tags$table(class = "table table-bordered table-striped",
                               tags$thead(tags$tr(
                                 tags$th("Parameter"), tags$th("Symbol"),
                                 tags$th("Role"), tags$th("Typical range"))),
                               tags$tbody(
                                 tags$tr(tags$td("ntree"),    tags$td("\\(B\\)"),
                                         tags$td("Number of trees; more trees → lower variance"),
                                         tags$td("100 – 500")),
                                 tags$tr(tags$td("mtry"),     tags$td("\\(m\\)"),
                                         tags$td("Features considered per split; lower = more decorrelation"),
                                         tags$td("\\(\\sqrt{p}\\) for classification")),
                                 tags$tr(tags$td("nodesize"), tags$td("—"),
                                         tags$td("Minimum leaf size; larger = regularisation / faster"),
                                         tags$td("1 – 10"))
                               )
                    ),
                    
                    # 6. Why RF for this data?
                    h3("6. Why Random Forest for the Pima Diabetes Dataset?"),
                    tags$ul(
                      tags$li(strong("Non-parametric:"),
                              " no distributional assumptions — handles skewed insulin / triceps data."),
                      tags$li(strong("Robust to correlated features:"),
                              " random feature selection decorrelates trees despite collinear predictors."),
                      tags$li(strong("Built-in validation:"),
                              " OOB error provides a reliable accuracy estimate without splitting data twice."),
                      tags$li(strong("Interpretability:"),
                              " variable importance ranks which clinical measurements matter most."),
                      tags$li(strong("Class imbalance:"),
                              " ~35% positive prevalence is well within RF's natural tolerance.")
                    ),
                    
                    # 7. Data methodology summary
                    h3("7. Data Science Lifecycle Applied"),
                    tags$ol(
                      tags$li(strong("Business understanding:"),
                              " predict diabetes risk from routine measurements for early intervention."),
                      tags$li(strong("Data understanding:"),
                              " 768 records, 8 numeric features, binary target; EDA reveals class imbalance
                         and zero-coded missing values in 5 columns."),
                      tags$li(strong("Data preparation:"),
                              " zeros in glucose, pressure, triceps, insulin, BMI replaced with column
                         medians (standard imputation for this dataset)."),
                      tags$li(strong("Modelling:"),
                              " stratified train/test split; Random Forest fitted with tunable
                         ntree, mtry, nodesize."),
                      tags$li(strong("Evaluation:"),
                              " Accuracy, Cohen's Kappa, AUC-ROC, and confusion matrix on held-out test set."),
                      tags$li(strong("Deployment:"),
                              " Interactive Shiny application hosted on shinyapps.io.")
                    )
                )
              )
      )
    )
  )
)

# ── SERVER ───────────────────────────────────────────────────
server <- function(input, output, session) {
  
  # ── Reactive: train model ──────────────────────────────────
  model_results <- eventReactive(input$train, {
    set.seed(42)
    n        <- nrow(df)
    idx      <- sample(seq_len(n), size = floor(input$split / 100 * n))
    train    <- df[idx,  ]
    test     <- df[-idx, ]
    
    rf <- randomForest(
      diabetes ~ .,
      data       = train,
      ntree      = input$ntree,
      mtry       = input$mtry,
      nodesize   = input$nodesize,
      importance = TRUE,
      keep.forest = TRUE
    )
    
    preds   <- predict(rf, test)
    probs   <- predict(rf, test, type = "prob")[, "pos"]
    cm      <- confusionMatrix(preds, test$diabetes, positive = "pos")
    roc_obj <- roc(as.numeric(test$diabetes) - 1, probs, quiet = TRUE)
    
    list(rf = rf, cm = cm, roc = roc_obj,
         preds = preds, probs = probs, test = test)
  })
  
  # ── Overview info boxes ────────────────────────────────────
  output$boxNRows <- renderInfoBox(
    infoBox("Observations", nrow(df), icon = icon("database"), color = "blue"))
  
  output$boxNFeat <- renderInfoBox(
    infoBox("Features", length(feature_names), icon = icon("list"), color = "green"))
  
  output$boxPrevalence <- renderInfoBox({
    pct <- round(mean(df$diabetes == "pos") * 100, 1)
    infoBox("Diabetes Prevalence", paste0(pct, "%"),
            icon = icon("heartbeat"), color = "red")
  })
  
  # ── Overview plots ─────────────────────────────────────────
  output$classPlot <- renderPlot({
    cnt <- as.data.frame(table(df$diabetes))
    names(cnt) <- c("Outcome","Count")
    cnt$Pct <- round(cnt$Count / sum(cnt$Count) * 100, 1)
    ggplot(cnt, aes(x = Outcome, y = Count, fill = Outcome)) +
      geom_col(width = 0.5) +
      geom_text(aes(label = paste0(Count, "\n(", Pct, "%)")),
                vjust = -0.3, size = 5) +
      scale_fill_manual(values = c("neg" = "#3498db", "pos" = "#e74c3c")) +
      labs(x = "Outcome", y = "Count") +
      theme_minimal(base_size = 14) + theme(legend.position = "none")
  })
  
  output$featHist <- renderPlot({
    ggplot(df, aes(x = .data[[input$featSel]], fill = diabetes)) +
      geom_histogram(bins = 28, alpha = 0.75, position = "identity") +
      scale_fill_manual(values = c("neg" = "#3498db", "pos" = "#e74c3c")) +
      labs(x = input$featSel, fill = "Outcome") +
      theme_minimal(base_size = 13)
  })
  
  # ── EDA ───────────────────────────────────────────────────
  output$dataTable <- renderDT(
    df,
    options = list(pageLength = 10, scrollX = TRUE),
    rownames = FALSE
  )
  
  output$boxPlot <- renderPlot({
    ggplot(df, aes(x = diabetes, y = .data[[input$boxFeat]], fill = diabetes)) +
      geom_boxplot(alpha = 0.75, outlier.colour = "red", outlier.alpha = 0.6) +
      scale_fill_manual(values = c("neg" = "#3498db", "pos" = "#e74c3c")) +
      labs(x = "Outcome", y = input$boxFeat, fill = "Outcome") +
      theme_minimal(base_size = 14)
  })
  
  output$scatPlot <- renderPlot({
    ggplot(df, aes(x = .data[[input$scatX]], y = .data[[input$scatY]], color = diabetes)) +
      geom_point(alpha = 0.55, size = 2.2) +
      scale_color_manual(values = c("neg" = "#3498db", "pos" = "#e74c3c")) +
      labs(x = input$scatX, y = input$scatY, color = "Outcome") +
      theme_minimal(base_size = 13)
  })
  
  output$corrPlot <- renderPlot({
    corr   <- round(cor(df[, feature_names]), 2)
    melted <- reshape2::melt(corr)
    ggplot(melted, aes(Var1, Var2, fill = value)) +
      geom_tile(color = "white", linewidth = 0.5) +
      geom_text(aes(label = value), size = 4) +
      scale_fill_gradient2(low = "#e74c3c", mid = "white",
                           high = "#2ecc71", midpoint = 0,
                           limits = c(-1, 1)) +
      theme_minimal(base_size = 13) +
      theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
      labs(x = "", y = "", fill = "Pearson r")
  })
  
  # ── Value boxes ───────────────────────────────────────────
  output$vbAcc <- renderValueBox({
    req(model_results())
    acc <- round(model_results()$cm$overall["Accuracy"] * 100, 1)
    valueBox(paste0(acc, "%"), "Test Accuracy",
             icon = icon("check-circle"), color = "green")
  })
  
  output$vbAUC <- renderValueBox({
    req(model_results())
    auc_v <- round(as.numeric(auc(model_results()$roc)), 3)
    valueBox(auc_v, "AUC-ROC",
             icon = icon("chart-area"), color = "blue")
  })
  
  output$vbKappa <- renderValueBox({
    req(model_results())
    kappa <- round(model_results()$cm$overall["Kappa"], 3)
    valueBox(kappa, "Cohen's Kappa",
             icon = icon("balance-scale"), color = "purple")
  })
  
  # ── Confusion matrix ──────────────────────────────────────
  output$confMat <- renderPlot({
    req(model_results())
    cm_df <- as.data.frame(model_results()$cm$table)
    ggplot(cm_df, aes(Reference, Prediction, fill = Freq)) +
      geom_tile(color = "white", linewidth = 1.2) +
      geom_text(aes(label = Freq), size = 11, fontface = "bold") +
      scale_fill_gradient(low = "#eaf4fb", high = "#2980b9") +
      labs(x = "Actual Label", y = "Predicted Label", fill = "Count") +
      theme_minimal(base_size = 15)
  })
  
  # ── ROC curve ─────────────────────────────────────────────
  output$rocPlot <- renderPlot({
    req(model_results())
    r <- model_results()$roc
    roc_df  <- data.frame(fpr = 1 - r$specificities,
                          tpr = r$sensitivities)
    auc_lbl <- paste("AUC =", round(as.numeric(auc(r)), 3))
    ggplot(roc_df, aes(fpr, tpr)) +
      geom_line(color = "#e74c3c", linewidth = 1.6) +
      geom_abline(slope = 1, intercept = 0,
                  linetype = "dashed", color = "grey60") +
      annotate("text", x = 0.65, y = 0.15,
               label = auc_lbl, size = 6.5, color = "#2c3e50") +
      labs(x = "False Positive Rate (1 − Specificity)",
           y = "True Positive Rate (Sensitivity)",
           title = "ROC Curve") +
      theme_minimal(base_size = 14)
  })
  
  # ── Variable importance ───────────────────────────────────
  output$varImp <- renderPlot({
    req(model_results())
    imp    <- importance(model_results()$rf)
    imp_df <- data.frame(Feature    = rownames(imp),
                         Importance = imp[, "MeanDecreaseGini"]) %>%
      arrange(Importance)
    imp_df$Feature <- factor(imp_df$Feature, levels = imp_df$Feature)
    
    ggplot(imp_df, aes(Importance, Feature, fill = Importance)) +
      geom_col() +
      scale_fill_gradient(low = "#aed6f1", high = "#1a5276") +
      labs(x = "Mean Decrease in Gini", y = "") +
      theme_minimal(base_size = 14) +
      theme(legend.position = "none")
  })
  
  # ── OOB error curve ───────────────────────────────────────
  output$oobPlot <- renderPlot({
    req(model_results())
    oob_df <- data.frame(
      Trees = seq_len(input$ntree),
      OOB   = model_results()$rf$err.rate[, "OOB"]
    )
    ggplot(oob_df, aes(Trees, OOB)) +
      geom_line(color = "#27ae60", linewidth = 1.3) +
      labs(x = "Number of Trees",
           y = "OOB Error Rate",
           title = "Convergence of OOB Error") +
      theme_minimal(base_size = 14)
  })
  
  # ── RF summary text ───────────────────────────────────────
  output$rfSummary <- renderPrint({
    req(model_results())
    print(model_results()$rf)
  })
}

# ── Launch ───────────────────────────────────────────────────
shinyApp(ui = ui, server = server)