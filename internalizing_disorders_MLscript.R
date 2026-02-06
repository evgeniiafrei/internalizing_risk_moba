### setup R ###
# Libraries required for analysis
library(WeightedROC)
library(dplyr)
library(glmnet)
library(pROC)
library(tibble)
library(caret)
library(ggplot2)
library(cowplot)
library(tidyr)
library(survival)
library(mice)

set.seed(123)

### MAIN ANALYSIS ###
# Estimate weights to later correct for selective Q-14year participation
ipw_q1 <- read.csv('all_eligible_forQ14.csv')  # all participants eligible to Q-14year 

ipw_q1$birth_year <- factor(ipw_q1$birth_year)
ipw_q1$health_region <- factor(ipw_q1$health_region)
ipw_q1$parity <- factor(ipw_q1$parity)
ipw_q1$birth_month <- factor(ipw_q1$birth_month)
ipw_q1$q14_reply <- as.integer(ipw_q1$q14_reply == 1)

ipw_m1 <- glm(q14_reply ~ sex + birth_year + mor_age + far_age + mor_innt + far_innt + mor_edu + far_edu + far_id_miss + 
                parity + birth_month + immigr + n_prev_q + civil_status + health_region + far_age_miss + mor_innt_miss + far_innt_miss + mor_edu_miss + 
                far_edu_miss + civil_status_miss + F_before14 + F_before14_mor + F_before14_far, data=ipw_q1, family = binomial())
summary(ipw_m1)

# get weights for participants
ipw_q1$p_hat <- predict(ipw_m1, type = "response"); summary(ipw_q1$p_hat)

# compute stabilized weights
pi_R <- mean(ipw_q1$q14_reply == 1); pi_R  # marginal response probability
min(ipw_q1$p_hat) # no zero values
ipw_q1$w_stab <- pi_R/ipw_q1$p_hat; summary(ipw_q1$w_stab)

# restrict to Q-14year responders only
df_resp <- subset(ipw_q1, q14_reply == 1); summary(df_resp$w_stab)
cap99 <- quantile(df_resp$w_stab, 0.99, na.rm = TRUE); cap99
df_resp$w_trim <- pmin(df_resp$w_stab, cap99)
summary(df_resp$w_trim)

# Plot trimmed weights
hist(df_resp$w_trim, breaks = 50,
     main = "Trimmed stabilized IPW weights (Q-14year responders)",
     xlab = "Weight")

# Load training and test sets
trainValid <- read.csv('training.csv')  
test <- read.csv('test.csv')

# Pre-residualize PRS
lm.anx.train = lm(ANX_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid, na.action = na.exclude)
lm.mdd.train = lm(MDD_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid, na.action = na.exclude)
lm.ptsd.train = lm(PTSD_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid, na.action = na.exclude)

trainValid$ANX_PRS_res = residuals(lm.anx.train)
trainValid$MDD_PRS_res = residuals(lm.mdd.train)
trainValid$PTSD_PRS_res = residuals(lm.ptsd.train)

test$ANX_PRS_res = test$ANX_PRS - predict(lm.anx.train, newdata=test)
test$MDD_PRS_res = test$MDD_PRS - predict(lm.mdd.train, newdata=test)
test$PTSD_PRS_res = test$PTSD_PRS - predict(lm.ptsd.train, newdata=test)
 
# Define predictors
predictor_vars_0 <- c("age", "sex")
predictor_vars_1 <- c("immigr" , "edu", 'income')
predictor_vars_2 <- c("F_ndd", "F_parent", "risk_icpc", "F_childOther", "F_child")

predictor_vars_3 <-  c("TV", "gaming", "SoMe", "sleep_score", "smoke", "alcohol", "trening")

predictor_vars_4 <- c("smfq_score", "phobia_score", "anx_score", "food_score", "scl_score", "rs_dbd")

predictor_vars_5 <- c("parent_conf", "parent_rel", "rses_score", "bull_score",
                      "joy_score",  "social_score","sdq_score", "swlc_score", "life_event", 
                      "ipip_extr", "ipip_agr", "ipip_cons", "ipip_stab", "ipip_iq")
  
predictor_vars_6 <- c('ANX_PRS_res', 'MDD_PRS_res', 'PTSD_PRS_res')

# Merge training and test sets with weights
trainValid <- trainValid %>%
  left_join(df_resp[, c("ID", "w_trim")], by = "ID")
stopifnot(!anyNA(trainValid$w_trim))

test <- test %>%
  left_join(df_resp[, c("ID", "w_trim")], by = "ID")
stopifnot(!anyNA(test$w_trim))

# Check data types 
str(trainvalid)
y_trainValid_all <- as.integer(trainValid$F_mood)  
y_test_all <- as.integer(test$F_mood)

stopifnot(all(y_trainValid_all %in% c(0L, 1L)))
stopifnot(all(y_test_all %in% c(0L, 1L)))


# Create folds
k_folds <- 10
set.seed(123); outer_folds <- createFolds(y_trainValid_all, k = k_folds, list = TRUE, returnTrain = TRUE)     

# Make foldid to pre-specify inner cross-validation folds
make_foldid <- function(y, k, seed) {
  set.seed(seed)
  folds <- createFolds(y, k = k, list = TRUE, returnTrain = FALSE)
  foldid <- integer(length(y))
  for (j in seq_along(folds)) foldid[folds[[j]]] <- j
  foldid
}

#Function to run glmnet with nested CV
nested_glmnet <- function(
    X_trainValid, y_trainValid,
    outer_folds,
    k_inner,
    alpha,
    case_label = 1,             
    weights = NULL             
) {
  outer_results <- list()
  n <- nrow(X_trainValid); oof_pred <- numeric(n)
  
  for (i in seq_along(outer_folds)) {
    train_idx <- outer_folds[[i]]
    test_idx <- setdiff(seq_len(nrow(X_trainValid)), train_idx)
    
    X_train_outer <- X_trainValid[train_idx, ]
    y_train_outer <- y_trainValid[train_idx]
    
    X_test_outer <- X_trainValid[test_idx, ]
    y_test_outer <- y_trainValid[test_idx]
    
    overlap <- intersect(train_idx, test_idx)
    
    if (length(overlap) > 0) {
      warning(sprintf("Train and test sets overlap! %d shared indices.", length(overlap)))
    } 
    
    cv_fit <- cv.glmnet(
      x = X_train_outer, y = y_train_outer,
      family = "binomial",
      alpha = alpha,
      nfolds = k_inner,
      type.measure = "auc",
      foldid = make_foldid(y_train_outer, k_inner, seed = 10000 + i)
    )
    
    p_test_outer <- as.numeric(predict(cv_fit, newx = X_test_outer, s = "lambda.min", type = "response"))
    
    roc_obj_outer <- pROC::roc(response = y_test_outer,
                   predictor = p_test_outer,
                   levels = c(0, 1),     
                   direction = "<"       
                   )       
    auc_outer <- as.numeric(pROC::auc(roc_obj_outer))
    
    # accumulate out-of-sample predictions
    oof_pred[test_idx] <- p_test_outer
    
    outer_results <- c(outer_results, auc_outer[1])
  }
  
  roc_obj_pooled <- pROC::roc(y_trainValid, oof_pred, levels = c(0, 1),      
                        direction = "<")
  auc_pooled <- pROC::auc(roc_obj_pooled)
  auc_pooled_ci_up <- pROC::ci(roc_obj_pooled)[3]
  auc_pooled_ci_low <- pROC::ci(roc_obj_pooled)[1]
    
  mean_auc <- mean(unlist(outer_results))
  
  results_tbl <- tibble(
    mean_auc = mean_auc,
    auc_pooled = auc_pooled[1],
    auc_pooled_ci_low = auc_pooled_ci_low, 
    auc_pooled_ci_up = auc_pooled_ci_up
  )
  
  return(list(
    result = results_tbl, oof_pred = oof_pred
  ))
}    

# Function to bootstrap test AUC
boot_auc <-function(pred, y_test, nboot = 1000, seed=NULL) {
  set.seed(seed)
  n <- length(y_test)
  aucs <- numeric(nboot)
  
  idx0 <- which(y_test == 0)
  idx1 <- which(y_test == 1)
  n0 <- length(idx0); n1 <- length(idx1)
  
  
  for (i in seq_len(nboot)) {
    idx <- sample(seq_len(n), n, replace=TRUE)
    s0 <- sample(idx0, n0, replace = TRUE)
    s1 <- sample(idx1, n1, replace = TRUE)
    idx <- c(s0, s1)
    roc_i <- pROC::roc(response=y_test[idx], predictor=pred[idx], quiet=TRUE, levels = c(0,1), direction='<')
    aucs[i] <- as.numeric(pROC::auc(roc_i))
  }
  return(aucs)
}

# Function to bootstrap delta AUC
boot_delta_auc <-function(pred1, pred2, y_test, nboot = 1000, seed=NULL) {
  set.seed(seed)
  n <- length(y_test)
  delta_auc <- numeric(nboot)
  
  idx0 <- which(y_test == 0)
  idx1 <- which(y_test == 1)
  n0 <- length(idx0); n1 <- length(idx1)

  for (i in seq_len(nboot)) {
    idx <- sample(seq_len(n), n, replace=TRUE)
    s0 <- sample(idx0, n0, replace = TRUE)
    s1 <- sample(idx1, n1, replace = TRUE)
    idx <- c(s0, s1)
    
    roc1 <- pROC::roc(response=y_test[idx], predictor=pred1[idx], quiet=TRUE, levels = c(0,1), direction='<')
    roc2 <- pROC::roc(response=y_test[idx], predictor=pred2[idx], quiet=TRUE, levels = c(0,1), direction='<')
    
    auc1 <- as.numeric(pROC::auc(roc1)); auc2 <- as.numeric(pROC::auc(roc2))
    delta_auc[i] <- auc2 - auc1
  }
  return(delta_auc)
}

# Null model: age and sex as the only predictors
X_trainValid_0 <- as.matrix(trainValid[, predictor_vars_0])
X_test_0 <- as.matrix(test[, predictor_vars_0])

res_0 <- nested_glmnet(X_trainValid = X_trainValid_0, y_trainValid = y_trainValid_all,
                      outer_folds = outer_folds,
                      k_inner = 10,
                      alpha = 0.5,
                      weights = NULL)  

# Fit final model on the whole training-validation set, estimate test AUC
set.seed(123)
final_fit_0 <- cv.glmnet(X_trainValid_0, y_trainValid_all,    
                         family = "binomial",
                         alpha = 0.5,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL,
                         standardize = TRUE)

# Calculate AUC on the hold-out test set
p_test_0 <- as.numeric(predict(final_fit_0, newx = X_test_0, s = "lambda.min", type = "response"))
roc_test_0 <- pROC::roc(response = y_test_all,
                       predictor = p_test_0,
                       levels = c(0, 1),      
                       direction = "<")       
auc_test_0 <- pROC::auc(roc_test_0); auc_test_0
roc_train_0_pooled <- pROC::roc(y_trainValid_all, res_0[[2]], levels = c(0,1), direction = "<")

# CI band for the TRAIN ROC curve
ci_tr_se_0 <- pROC::ci.se(roc_train_0_pooled, specificities = seq(0, 1, by = 0.01))

# Turn CI into a data frame for ggplot
ci_df_0 <- data.frame(
  fpr = 1 - as.numeric(rownames(ci_tr_se_0)),  # FPR = 1 - specificity
  ymin = ci_tr_se_0[,1],
  ymid = ci_tr_se_0[,2],
  ymax = ci_tr_se_0[,3]
)

p_0 <- pROC::ggroc(list(Train = roc_train_0_pooled, Test = roc_test_0), legacy.axes = TRUE) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  labs(
    x = "False Positive Rate (1 - Specificity)",
    y = "True Positive Rate (Sensitivity)",
    color = "Dataset"
  ) +
  theme_minimal(base_size = 14)

# Add CI ribbon for the TRAIN ROC
p_0 + geom_ribbon(
  data = ci_df_0,
  aes(x = fpr, ymin = ymin, ymax = ymax),
  inherit.aes = FALSE,
  fill = "grey40", alpha = 0.15
)

# Model 1: full socioeconomic data 
X_trainValid_1 <- as.matrix(trainValid[, c(predictor_vars_0,predictor_vars_1)])
X_test_1 <- as.matrix(test[, c(predictor_vars_0,predictor_vars_1)])

res_1 <- nested_glmnet(X_trainValid = X_trainValid_1, y_trainValid = y_trainValid_all,
                       #X_test = X_test_1, y_test = y_test_all,
                       outer_folds = outer_folds,
                       k_inner = 10,
                       alpha = 0.5,
                       weights = NULL)  

set.seed(123)
final_fit_1 <- cv.glmnet(X_trainValid_1, y_trainValid_all,    
                         family = "binomial",
                         alpha = 0.5,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL, 
                         standardize = TRUE)

# Calculate AUC on the hold-out test set
p_test_1 <- as.numeric(predict(final_fit_1, newx = X_test_1, s = "lambda.min", type = "response"))
roc_test_1 <- pROC::roc(response = y_test_all,
                        predictor = p_test_1,
                        levels = c(0, 1),      
                        direction = "<")       
auc_test_1 <- pROC::auc(roc_test_1); auc_test_1

# Plot training and test AUC together
roc_train_1_pooled <- pROC::roc(y_trainValid_all, res_1[[2]], levels = c(0,1), direction = "<")
ci_tr_se_1 <- pROC::ci.se(roc_train_1_pooled, specificities = seq(0, 1, by = 0.01))

ci_df_1 <- data.frame(
  fpr = 1 - as.numeric(rownames(ci_tr_se_1)),  
  ymin = ci_tr_se_1[,1],
  ymid = ci_tr_se_1[,2],
  ymax = ci_tr_se_1[,3]
)

p_1 <- pROC::ggroc(list(Train = roc_train_1_pooled, Test = roc_test_1), legacy.axes = TRUE) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  labs(x = NULL, y=NULL) + theme_minimal() + theme(legend.position= "none") +
  annotate("text", x = 0.75, y = 0.1, label = paste("AUC =", round(auc_test_1,3)), size = 3) +
  annotate("text", x = 0.75, y = 0.175, label = paste("Model 1"), size = 3)

# Add CI ribbon for the TRAIN ROC
p_1 <- p_1 + geom_ribbon(
  data = ci_df_1,
  aes(x = fpr, ymin = ymin, ymax = ymax),
  inherit.aes = FALSE,
  fill = "grey40", alpha = 0.15
)

# Model 2: socioeconomic data + clinical and family history 
X_trainValid_2 <- as.matrix(trainValid[, c(predictor_vars_0,predictor_vars_1,predictor_vars_2)])
X_test_2 <- as.matrix(test[, c(predictor_vars_0,predictor_vars_1,predictor_vars_2)])

res_2 <- nested_glmnet(X_trainValid = X_trainValid_2, y_trainValid = y_trainValid_all,
                       outer_folds = outer_folds,
                       k_inner = 10,
                       alpha = 0.5,
                       weights = NULL) 

set.seed(123)
final_fit_2 <- cv.glmnet(X_trainValid_2, y_trainValid_all,    
                         family = "binomial",
                         alpha = 0.5,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL, 
                         standardize = TRUE)

# Calculate AUC on the hold-out test set
p_test_2 <- as.numeric(predict(final_fit_2, newx = X_test_2, s = "lambda.min", type = "response"))
roc_test_2 <- pROC::roc(response = y_test_all,
                        predictor = p_test_2,
                        levels = c(0, 1),      
                        direction = "<")       
auc_test_2 <- pROC::auc(roc_test_2); auc_test_2

# Plot training and test AUC together
roc_train_2_pooled <- pROC::roc(y_trainValid_all, res_2[[2]], levels = c(0,1), direction = "<")
ci_tr_se_2 <- pROC::ci.se(roc_train_2_pooled, specificities = seq(0, 1, by = 0.01))

# Turn CI into a data frame for ggplot
ci_df_2 <- data.frame(
  fpr = 1 - as.numeric(rownames(ci_tr_se_2)),  # FPR = 1 - specificity
  ymin = ci_tr_se_2[,1],
  ymid = ci_tr_se_2[,2],
  ymax = ci_tr_se_2[,3]
)

p_2 <- pROC::ggroc(list(Train = roc_train_2_pooled, Test = roc_test_2), legacy.axes = TRUE) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  labs(x=NULL, y=NULL) + theme_minimal() + 
  theme(legend.position= "none", axis.text.y = element_blank()) +
  annotate("text", x = 0.75, y = 0.1,
           label = paste("AUC =", round(auc_test_2, 3)),
           size = 3)+
  annotate("text", x = 0.75, y = 0.175, label = paste("Model 2"), size = 3)

# Add CI ribbon for the TRAIN ROC
p_2 <- p_2 + geom_ribbon(
  data = ci_df_2,
  aes(x = fpr, ymin = ymin, ymax = ymax),
  inherit.aes = FALSE,
  fill = "grey40", alpha = 0.15
)
p_2

# Model 3: add health and lifestyle factors 
X_trainValid_3 <- as.matrix(trainValid[, c(predictor_vars_0,predictor_vars_1,predictor_vars_2,predictor_vars_3)])
X_test_3 <- as.matrix(test[, c(predictor_vars_0,predictor_vars_1,predictor_vars_2,predictor_vars_3)])

res_3 <- nested_glmnet(X_trainValid = X_trainValid_3, y_trainValid = y_trainValid_all,
                       outer_folds = outer_folds,
                       k_inner = 10,
                       alpha = 0.5,
                       weights = NULL) 

set.seed(123)
final_fit_3 <- cv.glmnet(X_trainValid_3, y_trainValid_all,    
                         family = "binomial",
                         alpha = 0.5,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL, 
                         standardize = TRUE)

# Calculate AUC on the hold-out test set
p_test_3 <- as.numeric(predict(final_fit_3, newx = X_test_3, s = "lambda.min", type = "response"))
roc_test_3 <- pROC::roc(response = y_test_all,
                        predictor = p_test_3,
                        levels = c(0, 1),      
                        direction = "<")      
auc_test_3 <- pROC::auc(roc_test_3); auc_test_3

# Plot training and test AUC together
roc_train_3_pooled <- pROC::roc(y_trainValid_all, res_3[[2]], levels = c(0,1), direction = "<")
ci_tr_se_3 <- pROC::ci.se(roc_train_3_pooled, specificities = seq(0, 1, by = 0.01))

# Turn CI into a data frame for ggplot
ci_df_3 <- data.frame(
  fpr = 1 - as.numeric(rownames(ci_tr_se_3)),  # FPR = 1 - specificity
  ymin = ci_tr_se_3[,1],
  ymid = ci_tr_se_3[,2],
  ymax = ci_tr_se_3[,3]
)

p_3 <- pROC::ggroc(list(Train = roc_train_3_pooled, Test = roc_test_3), legacy.axes = TRUE) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  labs(x = NULL, y=NULL) + theme_minimal() +
  theme(legend.position= "none",  axis.text.y = element_blank()) +
  annotate("text", x = 0.75, y = 0.1,
           label = paste("AUC =", round(auc_test_3, 3)),
           size = 3) +
  annotate("text", x = 0.75, y = 0.175, label = paste("Model 3"), size = 3)

# Add CI ribbon for the TRAIN ROC
p_3 <- p_3 + geom_ribbon(
  data = ci_df_3,
  aes(x = fpr, ymin = ymin, ymax = ymax),
  inherit.aes = FALSE,
  fill = "grey40", alpha = 0.15
)
p_3

# Model 4: add mental health symptoms 
X_trainValid_4 <- as.matrix(trainValid[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, predictor_vars_4)])
X_test_4 <- as.matrix(test[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, predictor_vars_4)])

res_4 <- nested_glmnet(X_trainValid = X_trainValid_4, y_trainValid = y_trainValid_all,
                       outer_folds = outer_folds,
                       k_inner = 10,
                       alpha = 0.5,
                       weights = NULL) 

set.seed(123)
final_fit_4 <- cv.glmnet(X_trainValid_4, y_trainValid_all,    
                         family = "binomial",
                         alpha = 0.5,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL, 
                         standardize = TRUE)

# Calculate AUC on the hold-out test set
p_test_4 <- as.numeric(predict(final_fit_4, newx = X_test_4, s = "lambda.min", type = "response"))
roc_test_4 <- pROC::roc(response = y_test_all,
                        predictor = p_test_4,
                        levels = c(0, 1),      # ensure correct ordering
                        direction = "<")       # "<" means higher probs -> class 1
auc_test_4 <- pROC::auc(roc_test_4); auc_test_4

# Plot training and test AUC together
roc_train_4_pooled <- pROC::roc(y_trainValid_all, res_4[[2]], levels = c(0,1), direction = "<")
ci_tr_se_4 <- pROC::ci.se(roc_train_4_pooled, specificities = seq(0, 1, by = 0.01))

# Turn CI into a data frame for ggplot
ci_df_4 <- data.frame(
  fpr = 1 - as.numeric(rownames(ci_tr_se_4)),  # FPR = 1 - specificity
  ymin = ci_tr_se_4[,1],
  ymid = ci_tr_se_4[,2],
  ymax = ci_tr_se_4[,3]
)

p_4 <- pROC::ggroc(list(Train = roc_train_4_pooled, Test = roc_test_4), legacy.axes = TRUE) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  labs(x = NULL, y=NULL) + theme_minimal() + theme(legend.position= "none") +
  annotate("text", x = 0.75, y = 0.1,
           label = paste("AUC =", round(auc_test_4,3)),
           size = 3) +
  annotate("text", x = 0.75, y = 0.175, label = paste("Model 4"), size = 3)
 
# Add CI ribbon for the TRAIN ROC
p_4 <- p_4 + geom_ribbon(
  data = ci_df_4,
  aes(x = fpr, ymin = ymin, ymax = ymax),
  inherit.aes = FALSE,
  fill = "grey40", alpha = 0.15
)

# Model 5: add psychosocial domain
X_trainValid_5 <- as.matrix(trainValid[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, predictor_vars_4, predictor_vars_5)])
X_test_5 <- as.matrix(test[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, predictor_vars_4, predictor_vars_5)])

res_5 <- nested_glmnet(X_trainValid = X_trainValid_5, y_trainValid = y_trainValid_all,
                       outer_folds = outer_folds,
                       k_inner = 10,
                       alpha = 0.5,
                       weights = NULL) 

set.seed(123)
final_fit_5 <- cv.glmnet(X_trainValid_5, y_trainValid_all,    
                         family = "binomial",
                         alpha = 0.5,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL, 
                         standardize = TRUE)

# Calculate AUC on the hold-out test set
p_test_5 <- as.numeric(predict(final_fit_5, newx = X_test_5, s = "lambda.min", type = "response"))
roc_test_5 <- pROC::roc(response = y_test_all,
                        predictor = p_test_5,
                        levels = c(0, 1),      # ensure correct ordering
                        direction = "<")       # "<" means higher probs -> class 1
auc_test_5 <- pROC::auc(roc_test_5); auc_test_5

# Plot training and test AUC together
roc_train_5_pooled <- pROC::roc(y_trainValid_all, res_5[[2]], levels = c(0,1), direction = "<")
ci_tr_se_5 <- pROC::ci.se(roc_train_5_pooled, specificities = seq(0, 1, by = 0.01))

# Turn CI into a data frame for ggplot
ci_df_5 <- data.frame(
  fpr = 1 - as.numeric(rownames(ci_tr_se_5)),  # FPR = 1 - specificity
  ymin = ci_tr_se_5[,1],
  ymid = ci_tr_se_5[,2],
  ymax = ci_tr_se_5[,3]
)

p_5 <- pROC::ggroc(list(Train = roc_train_5_pooled, Test = roc_test_5), legacy.axes = TRUE) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  labs(x = NULL, y=NULL) + theme_minimal() +  
  theme(legend.position= "none",  axis.text.y = element_blank()) +
  annotate("text", x = 0.75, y = 0.1,
           label = paste("AUC =", round(auc_test_5,3)),
           size = 3) +
  annotate("text", x = 0.75, y = 0.175, label = paste("Model 5"), size = 3)

# Add CI ribbon for the TRAIN ROC
p_5 <- p_5 + geom_ribbon(
  data = ci_df_5,
  aes(x = fpr, ymin = ymin, ymax = ymax),
  inherit.aes = FALSE,
  fill = "grey40", alpha = 0.15
)

# Model 6: add PRSs
X_trainValid_6 <- as.matrix(trainValid[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, predictor_vars_4, predictor_vars_5, predictor_vars_6)])
X_test_6 <- as.matrix(test[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, predictor_vars_4, predictor_vars_5, predictor_vars_6)])

res_6 <- nested_glmnet(X_trainValid = X_trainValid_6, y_trainValid = y_trainValid_all,
                       outer_folds = outer_folds,
                       k_inner = 10,
                       alpha = 0.5,
                       weights = NULL) 

set.seed(123)
final_fit_6 <- cv.glmnet(X_trainValid_6, y_trainValid_all,    
                         family = "binomial",
                         alpha = 0.5,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL, 
                         standardize = TRUE)

# Calculate AUC on the hold-out test set
p_test_6 <- as.numeric(predict(final_fit_6, newx = X_test_6, s = "lambda.min", type = "response"))
roc_test_6 <- pROC::roc(response = y_test_all,
                        predictor = p_test_6,
                        levels = c(0, 1),      # ensure correct ordering
                        direction = "<")       # "<" means higher probs -> class 1
auc_test_6 <- pROC::auc(roc_test_6); auc_test_6

# Plot training and test AUC together
roc_train_6_pooled <- pROC::roc(y_trainValid_all, res_6[[2]], levels = c(0,1), direction = "<")
ci_tr_se_6 <- pROC::ci.se(roc_train_6_pooled, specificities = seq(0, 1, by = 0.01))

# Turn CI into a data frame for ggplot
ci_df_6 <- data.frame(
  fpr = 1 - as.numeric(rownames(ci_tr_se_6)),  # FPR = 1 - specificity
  ymin = ci_tr_se_6[,1],
  ymid = ci_tr_se_6[,2],
  ymax = ci_tr_se_6[,3]
)

p_6 <- pROC::ggroc(list(Train = roc_train_6_pooled, Test = roc_test_6), legacy.axes = TRUE) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  labs(x = NULL, y=NULL) + theme_minimal() + 
  theme(legend.position= "none", axis.text.y = element_blank()) +
  annotate("text", x = 0.75, y = 0.1,
           label = paste("AUC =", round(auc_test_6,3)),
           #label = paste("AUC =", 0.732),
           size = 3) +
  annotate("text", x = 0.75, y = 0.175, label = paste("Model 6"), size = 3) 

# Add CI ribbon for the TRAIN ROC
p_6 <- p_6 + geom_ribbon(
  data = ci_df_6,
  aes(x = fpr, ymin = ymin, ymax = ymax),
  inherit.aes = FALSE,
  fill = "grey40", alpha = 0.15
)

# Combine all plots together 
combined_auc_plot <- plot_grid(p_1, p_2, p_3, p_4, p_5, p_6, labels = "AUTO", ncol = 3, label_size=9, label_x = 0.15)
final_auc_plot <- ggdraw(combined_auc_plot) +
  draw_label("False Positive Rate (1 - Specificity)", x = 0.5, y = 0, vjust = 1, size = 11) +
  draw_label("True Positive Rate (Sensitivity)", x = 0, y = 0.5, angle = 90, vjust = -0.5, size = 11) +
  theme(plot.margin = margin(b = 20, l = 20, unit = "pt"))  # give room for labels
final_auc_plot

# Test AUCs, bootstrap
preds <- list(p_test_0, p_test_1, p_test_2, p_test_3, p_test_4, p_test_5, p_test_6)

results <- lapply(seq_along(preds), function(i) {
  aucs <- boot_auc(preds[[i]], y_test_all, nboot = 1000, seed=123+i)
  roc_test <- pROC::roc(response = y_test_all, predictor = preds[[i]], levels = c(0, 1), quiet=TRUE, direction = "<")
  auc_hat <- as.numeric(pROC::auc(roc_test))
    
  tibble(
    model   = i-1,                        
    auc_hat = auc_hat,
    ci_low  = quantile(aucs, 0.025),
    ci_high = quantile(aucs, 0.975)
  )
})

df_results <- bind_rows(results)
df_results
write.csv(df_results, 'auc_test_bootstrap.csv')


# Performance metrics at the optimal threshold
# Function for computing performance metrics

compute_metrics <- function(model_name, p_train, p_test, y_train, y_test) {
  # Youden threshold from TRAIN (pooled CV predictions)
  roc_tr <- pROC::roc(y_train, p_train, quiet = TRUE, levels=c(0,1))
  thr    <- as.numeric(pROC::coords(roc_tr, x = "best", best.method = "youden")["threshold"])
  
  # Apply to TEST
  pred_class_test <- ifelse(p_test >= thr, 1, 0)
  
  # Confusion matrix + metrics on TEST
  cm <- caret::confusionMatrix(
    factor(pred_class_test, levels = c(0, 1)),
    factor(y_test, levels = c(0, 1)), positive='1'
  )
  
  tibble(
    model        = model_name,
    threshold    = thr,
    sensitivity  = as.numeric(cm$byClass["Sensitivity"]),
    specificity  = as.numeric(cm$byClass["Specificity"]),
    ppv          = as.numeric(cm$byClass["Pos Pred Value"]),
    npv          = as.numeric(cm$byClass["Neg Pred Value"]),
    balanced_acc = (as.numeric(cm$byClass["Sensitivity"]) + as.numeric(cm$byClass["Specificity"])) / 2,
    tp = cm$table[2,2], fp = cm$table[2,1],
    tn = cm$table[1,1], fn = cm$table[1,2]
  )
}

# Inputs for the function: y_trainValid_all, y_test_all - true labels; p_train_list, p_test_list - named lists of predicted probs per model
p_train_list <- list(Model1 = res_1[[2]], Model2 = res_2[[2]], Model3 = res_3[[2]], Model4 = res_4[[2]], Model5 = res_5[[2]], Model6 = res_6[[2]])
p_test_list  <- list(Model1 = p_test_1, Model2 = p_test_2, Model3 = p_test_3, Model4 = p_test_4, Model5 = p_test_5, Model6 = p_test_6)

metrics_list <- lapply(names(p_train_list), function(m) {
  compute_metrics(m,
                  p_train = p_train_list[[m]],
                  p_test  = p_test_list[[m]],
                  y_train = y_trainValid_all,
                  y_test  = y_test_all)
})
# Bind all rows into one tibble
metrics_res <- bind_rows(metrics_list)
metrics_res
write.csv(metrics_res, 'metrics_youden_pointEstimates.csv')

# Bootstrapping - for performance metrics
boot_metrics <-function(model_name, nboot = 1000, p_train, p_test, y_train, y_test, seed=NULL) {
  set.seed(seed)
  # Youden threshold from TRAIN (pooled CV predictions)
  roc_tr <- pROC::roc(y_train, p_train, quiet = TRUE, levels = c(0,1), direction = "<")
  thr    <- as.numeric(pROC::coords(roc_tr, x = "best", best.method = "youden")["threshold"])
  
  n <- length(p_test)
  
  idx0 <- which(y_test == 0)
  idx1 <- which(y_test == 1)
  n0 <- length(idx0); n1 <- length(idx1)
  
  acc_bal <- numeric(nboot)
  sensitivity <- numeric(nboot)
  specificity <- numeric(nboot)
  ppv <- numeric(nboot)
  npv <- numeric(nboot)
  
  for (i in 1:nboot) {                   # stratified bootstrap
    s0 <- sample(idx0, n0, replace = TRUE)
    s1 <- sample(idx1, n1, replace = TRUE)
    idx <- c(s0, s1)
    
    # Apply to TEST
    pred_class_test_boot <- ifelse(p_test[idx] >= thr, 1, 0)
    
    # Confusion matrix + metrics on TEST
    cm <- caret::confusionMatrix(
      factor(pred_class_test_boot, levels = c(0, 1)),
      factor(y_test[idx], levels = c(0, 1)), positive='1'
    )
    
    sensitivity[i] <- as.numeric(cm$byClass["Sensitivity"])
    specificity[i] <- as.numeric(cm$byClass["Specificity"])
    ppv[i] <- as.numeric(cm$byClass["Pos Pred Value"])
    npv[i] <- as.numeric(cm$byClass["Neg Pred Value"])
    acc_bal[i] <- (as.numeric(cm$byClass["Sensitivity"]) + as.numeric(cm$byClass["Specificity"])) / 2
  }
  
  metrics = tibble(
    model        = model_name,
    threshold    = thr,
    sensitivity_mean  = mean(sensitivity),
    sensitivity_ci_low  = quantile(sensitivity, 0.025),
    sensitivity_ci_high = quantile(sensitivity, 0.975),
    specificity_mean  = mean(specificity),
    specificity_ci_low  = quantile(specificity, 0.025),
    specificity_ci_high = quantile(specificity, 0.975), 
    ppv_mean          = mean(ppv),
    ppv_ci_low = quantile(ppv, 0.025),
    ppv_ci_high = quantile(ppv, 0.975),
    npv_mean          = mean(npv),
    npv_ci_low = quantile(npv, 0.025),
    npv_ci_high = quantile(npv, 0.975),
    acc_bal_mean = mean(acc_bal),
    acc_bal_ci_low = quantile(acc_bal, 0.025),
    acc_bal_ci_high = quantile(acc_bal, 0.975)
  )
}

p_train_list <- list(res_1[[2]], res_2[[2]], res_3[[2]], res_4[[2]], res_5[[2]], res_6[[2]])
p_test_list  <- list(p_test_1, p_test_2, p_test_3, p_test_4, p_test_5, p_test_6)

metrics_boot <- lapply(seq_along(p_train_list), function(i) {
  boot_metrics(i,
               p_train = p_train_list[[i]],
               p_test  = p_test_list[[i]],
               y_train = y_trainValid_all,
               y_test  = y_test_all, seed = 123+i)
})

metrics_boot_res <- bind_rows(metrics_boot)
write.csv(metrics_boot_res, 'metrics_youden_bootstrapOnly.csv')  # NB gives bootstrap means

# Performance metrics at 50% sensitivity threshold

# get the train threshold that achieves 50% sensitivity
thr_50sens <- function(p_train, y_train, target_sens = 0.50) {
  roc_tr <- pROC::roc(response = y_train, predictor = p_train,
                      levels = c(0,1), direction = "<", quiet = TRUE)
  thr_df <- as.data.frame(pROC::coords(
    roc_tr, x = "all",
    ret = c("threshold","sensitivity","specificity"),
    transpose = FALSE
  ))

  thr_df$dist <- abs(thr_df$sensitivity - target_sens)
  thr_df <- thr_df[order(thr_df$dist), ]
  
  as.numeric(thr_df$threshold[1])
}

compute_metrics_50sens <- function(model_name, p_train, p_test, y_train, y_test) {
  
  thr <- thr_50sens(p_train, y_train, target_sens = 0.50)

  # Apply to TEST
  pred_class_test <- ifelse(p_test >= thr, 1, 0)
  
  # Confusion matrix + metrics on TEST
  cm <- caret::confusionMatrix(
    factor(pred_class_test, levels = c(0, 1)),
    factor(y_test, levels = c(0, 1)), positive='1'
  )
  
  tibble(
    model        = model_name,
    threshold    = thr,
    sensitivity  = as.numeric(cm$byClass["Sensitivity"]),
    specificity  = as.numeric(cm$byClass["Specificity"]),
    ppv          = as.numeric(cm$byClass["Pos Pred Value"]),
    npv          = as.numeric(cm$byClass["Neg Pred Value"]),
    balanced_acc = (as.numeric(cm$byClass["Sensitivity"]) + as.numeric(cm$byClass["Specificity"])) / 2,
    tp = cm$table[2,2], fp = cm$table[2,1],
    tn = cm$table[1,1], fn = cm$table[1,2]
  )
}

boot_metrics_50sens <-function(model_name, nboot = 1000, p_train, p_test, y_train, y_test, seed=NULL) {
  set.seed(seed)
  
  thr <- thr_50sens(p_train, y_train, target_sens = 0.50)
  
  n <- length(p_test)
  
  idx0 <- which(y_test == 0)
  idx1 <- which(y_test == 1)
  n0 <- length(idx0); n1 <- length(idx1)
  
  acc_bal <- numeric(nboot)
  sensitivity <- numeric(nboot)
  specificity <- numeric(nboot)
  ppv <- numeric(nboot)
  npv <- numeric(nboot)
  
  for (i in 1:nboot) {                   # stratified bootstrap
    s0 <- sample(idx0, n0, replace = TRUE)
    s1 <- sample(idx1, n1, replace = TRUE)
    idx <- c(s0, s1)
    
    # Apply to TEST
    pred_class_test_boot <- ifelse(p_test[idx] >= thr, 1, 0)
    
    # Confusion matrix + metrics on TEST
    cm <- caret::confusionMatrix(
      factor(pred_class_test_boot, levels = c(0, 1)),
      factor(y_test[idx], levels = c(0, 1)), positive='1'
    )
    
    sensitivity[i] <- as.numeric(cm$byClass["Sensitivity"])
    specificity[i] <- as.numeric(cm$byClass["Specificity"])
    ppv[i] <- as.numeric(cm$byClass["Pos Pred Value"])
    npv[i] <- as.numeric(cm$byClass["Neg Pred Value"])
    acc_bal[i] <- (as.numeric(cm$byClass["Sensitivity"]) + as.numeric(cm$byClass["Specificity"])) / 2
  }
  
  metrics = tibble(
    model        = model_name,
    threshold    = thr,
    sensitivity_mean  = mean(sensitivity),
    sensitivity_ci_low  = quantile(sensitivity, 0.025),
    sensitivity_ci_high = quantile(sensitivity, 0.975),
    specificity_mean  = mean(specificity),
    specificity_ci_low  = quantile(specificity, 0.025),
    specificity_ci_high = quantile(specificity, 0.975), 
    ppv_mean          = mean(ppv),
    ppv_ci_low = quantile(ppv, 0.025),
    ppv_ci_high = quantile(ppv, 0.975),
    npv_mean          = mean(npv),
    npv_ci_low = quantile(npv, 0.025),
    npv_ci_high = quantile(npv, 0.975),
    acc_bal_mean = mean(acc_bal),
    acc_bal_ci_low = quantile(acc_bal, 0.025),
    acc_bal_ci_high = quantile(acc_bal, 0.975)
  )
}

p_train_list <- list(Model1 = res_1[[2]], Model2 = res_2[[2]], Model3 = res_3[[2]], Model4 = res_4[[2]], Model5 = res_5[[2]], Model6 = res_6[[2]])
p_test_list  <- list(Model1 = p_test_1, Model2 = p_test_2, Model3 = p_test_3, Model4 = p_test_4, Model5 = p_test_5, Model6 = p_test_6)

metrics_list_50sens <- lapply(names(p_train_list), function(m) {
  compute_metrics_50sens(m,
                  p_train = p_train_list[[m]],
                  p_test  = p_test_list[[m]],
                  y_train = y_trainValid_all,
                  y_test  = y_test_all)
})

p_train_list <- list(res_1[[2]], res_2[[2]], res_3[[2]], res_4[[2]], res_5[[2]], res_6[[2]])
p_test_list  <- list(p_test_1, p_test_2, p_test_3, p_test_4, p_test_5, p_test_6)

metrics_50sens_res <- bind_rows(metrics_list_50sens)
write.csv(metrics_50sens_res, 'metrics_50sens_pointEstimates.csv')

metrics_list_50sens_boot <- lapply(seq_along(p_train_list), function(i) {
  boot_metrics_50sens(i, seed = 123+i,
                     p_train = p_train_list[[i]],
                     p_test  = p_test_list[[i]],
                     y_train = y_trainValid_all,
                     y_test  = y_test_all)
})

# Bind all rows into one tibble
metrics_res_50sens_boot <- bind_rows(metrics_list_50sens_boot)
write.csv(metrics_res_50sens_boot, 'metrics_50sens_boostrapOnly.csv')

# Odds ratios, OR80/20

or_8020 <- function(y, p, corr=0.5) {

  q20 <- quantile(p, 0.20, na.rm=TRUE)
  q80 <- quantile(p, 0.80, na.rm=TRUE)
  
  high <- p >= q80
  low  <- p <= q20
  mid <- !low & !high
  
  or_from_groups <- function(exposed, reference) {
    a <- sum(y[exposed]   == 1)
    b <- sum(y[exposed]   == 0)
    c <- sum(y[reference] == 1)
    d <- sum(y[reference] == 0)
    if (any(c(a,b,c,d) == 0)) { a <- a + corr; b <- b + corr; c <- c + corr; d <- d + corr }
    
    (a * d) / (b * c)
  }
  
  c(high_vs_low  = or_from_groups(high, low),
    mid_vs_low   = or_from_groups(mid,  low),
    high_vs_rest = or_from_groups(high, !high))
}

boot_or_vec <- function(y, p, nboot = 1000, corr = 0.5, seed=123) {
  set.seed(seed)
  n <- length(y); stopifnot(length(p) == n) # safety check
  
  ors_mat <- matrix(NA_real_, nrow = nboot, ncol = 3) 
  colnames(ors_mat) <- c("high_vs_low","mid_vs_low","high_vs_rest")

  for (i in seq_len(nboot)) {
    idx <- sample.int(n, n, replace = TRUE)
    ors_mat[i, ] <- or_8020(y[idx], p[idx], corr = corr)  # recompute cutoffs within each bootstrap
  }
  or_hat <- or_8020(y, p, corr = corr)[colnames(ors_mat)] # point estimate of the original data
  
  # summarize
  contrasts <- colnames(ors_mat)
  tibble(
    contrast = contrasts,
    OR       = as.numeric(or_hat),
    CI_low   = exp(apply(log(ors_mat), 2, stats::quantile, probs = 0.025, na.rm = TRUE)),
    CI_high  = exp(apply(log(ors_mat), 2, stats::quantile, probs = 0.975, na.rm = TRUE))   # 2: operate column-wise
  )
}

results_or <- lapply(seq_along(preds), function(i) {
  ors <- boot_or_vec(y_test_all, preds[[i]], nboot = 1000, seed = 123+i)
  ors$model <- i-1
  ors <- ors[, c("model", "contrast", "OR", "CI_low", "CI_high")]
  ors
})

df_results_or <- bind_rows(results_or)
write.csv(df_results_or, 'or_pointEstimatesAndBootstrap.csv', row.names = FALSE)


# Percentage of events
events_8020 <- function(y, p) {
  # define cutoffs
  q20 <- quantile(p, 0.20, na.rm=TRUE)
  q80 <- quantile(p, 0.80, na.rm=TRUE)
  
  high <- p >= q80
  low  <- p <= q20
  mid <- !low & !high
  
  events_high <- sum(y[high]==1)/length(y[high])
  events_mid <- sum(y[mid]==1)/length(y[mid])
  events_low <- sum(y[low]==1)/length(y[low])
  
  tibble(
    events_high = events_high,
    events_mid = events_mid,
    events_low = events_low
  )
}

results_events <- lapply(seq_along(preds), function(i) {
  events <- events_8020(y_test_all, preds[[i]])
  events$model <- i-1
  events <- events[, c("model", "events_high", "events_mid", "events_low")]
  events
})
df_results_events <- bind_rows(results_events)
write.csv(df_results_events, 'events_percent.csv')


# Evaluate the full model at different alpha levels
# Alpha 0.0
res_6_00 <- nested_glmnet(X_trainValid = X_trainValid_6, y_trainValid = y_trainValid_all,
                           outer_folds = outer_folds,
                           k_inner = 10,
                           alpha = 0,
                           weights = NULL) 

set.seed(123)
final_fit_6_00 <- cv.glmnet(X_trainValid_6, y_trainValid_all,    
                             family = "binomial",
                             alpha = 0,
                             type.measure = "auc",
                             nfolds = 10,
                             weights = NULL, 
                             standardize = TRUE)

p_test_6_00 <- as.numeric(predict(final_fit_6_00, newx = X_test_6, s = "lambda.min", type = "response"))
roc_test_6_00 <- pROC::roc(response = y_test_all,
                            predictor = p_test_6_00,
                            levels = c(0, 1),      
                            direction = "<")       

# Alpha 0.25
res_6_025 <- nested_glmnet(X_trainValid = X_trainValid_6, y_trainValid = y_trainValid_all,
                       outer_folds = outer_folds,
                       k_inner = 10,
                       alpha = 0.25,
                       weights = NULL) 

set.seed(123)
final_fit_6_025 <- cv.glmnet(X_trainValid_6, y_trainValid_all,    
                         family = "binomial",
                         alpha = 0.25,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL, 
                         standardize = TRUE)

# Calculate AUC on the hold-out test set
p_test_6_025 <- as.numeric(predict(final_fit_6_025, newx = X_test_6, s = "lambda.min", type = "response"))
roc_test_6_025 <- pROC::roc(response = y_test_all,
                        predictor = p_test_6_025,
                        levels = c(0, 1),      
                        direction = "<")      

# Alpha 0.75 
res_6_075 <- nested_glmnet(X_trainValid = X_trainValid_6, y_trainValid = y_trainValid_all,
                           outer_folds = outer_folds,
                           k_inner = 10,
                           alpha = 0.75,
                           weights = NULL) 

set.seed(123)
final_fit_6_075 <- cv.glmnet(X_trainValid_6, y_trainValid_all,    
                             family = "binomial",
                             alpha = 0.75,
                             type.measure = "auc",
                             nfolds = 10,
                             weights = NULL, 
                             standardize = TRUE)

# Calculate AUC on the hold-out test set
p_test_6_075 <- as.numeric(predict(final_fit_6_075, newx = X_test_6, s = "lambda.min", type = "response"))
roc_test_6_075 <- pROC::roc(response = y_test_all,
                            predictor = p_test_6_075,
                            levels = c(0, 1),     
                            direction = "<")       

# Alpha 1.0 
res_6_100 <- nested_glmnet(X_trainValid = X_trainValid_6, y_trainValid = y_trainValid_all,
                           outer_folds = outer_folds,
                           k_inner = 10,
                           alpha = 1,
                           weights = NULL) 

set.seed(123)
final_fit_6_100 <- cv.glmnet(X_trainValid_6, y_trainValid_all,    
                             family = "binomial",
                             alpha = 1,
                             type.measure = "auc",
                             nfolds = 10,
                             weights = NULL, 
                             standardize = TRUE)

# Calculate AUC on the hold-out test set
p_test_6_100 <- as.numeric(predict(final_fit_6_100, newx = X_test_6, s = "lambda.min", type = "response"))
roc_test_6_100 <- pROC::roc(response = y_test_all,
                            predictor = p_test_6_100,
                            levels = c(0, 1),      
                            direction = "<")       

preds_alphas <- list(p_test_6_00, p_test_6_025, p_test_6_075, p_test_6_100)
alphas <- c(0, 0.25, 0.75, 1)

results_alphas <- lapply(seq_along(preds_alphas), function(i) {
  aucs <- boot_auc(preds_alphas[[i]], y_test_all, nboot = 1000, seed=123+i)
  roc_test <- pROC::roc(response = y_test_all, predictor = preds_alphas[[i]], levels = c(0, 1), direction = "<")
  auc_hat <- as.numeric(pROC::auc(roc_test))
  
  tibble(
    model   = paste0("alpha_", alphas[i]),                         
    auc_hat   = auc_hat,
    ci_low  = quantile(aucs, 0.025),
    ci_high = quantile(aucs, 0.975)
  )
})

df_results_alphas <- bind_rows(results_alphas)
df_results_alphas
write.csv(df_results_alphas, 'results_differentAlphas_auc.csv')


# Inputs for the metrics function
p_train_list_alphas <- list(res_6_00[[2]], res_6_025[[2]], res_6_075[[2]], res_6_100[[2]])
p_test_list_alphas  <- list(p_test_6_00, p_test_6_025, p_test_6_075, p_test_6_100)

metrics_list_alphas <- lapply(seq_along(p_train_list_alphas), function(i) {
  compute_metrics(model   = paste0("alpha_", alphas[i]),
                  p_train = p_train_list_alphas[[i]],
                  p_test  = p_test_list_alphas[[i]],
                  y_train = y_trainValid_all,
                  y_test  = y_test_all)
})

metrics_res_alphas <- bind_rows(metrics_list_alphas)
write.csv(metrics_res_alphas, 'performance_differentAlphas_pointEstimates.csv')

metrics_boot_alphas <- lapply(seq_along(p_train_list_alphas), function(i) {
  boot_metrics(i,
               p_train = p_train_list_alphas[[i]],
               p_test  = p_test_list_alphas[[i]],
               y_train = y_trainValid_all,
               y_test  = y_test_all, seed=123+i)
})

metrics_res_boot_alphas <- bind_rows(metrics_boot_alphas)
write.csv(metrics_res_boot_alphas, 'performance_differentAlphas_bootstrapOnly.csv')

# Visualization
autoplot(mmod, curvetype = "PRC") +
  coord_cartesian(ylim = c(0.0, 0.75)) +
  labs(x = "Recall", y = "Precision", title = "Precision-Recall Curves (Test Set)") +
  scale_color_discrete(name='Model', labels = c("Model 1", "Model 2", "Model 3", "Model 4", "Model 5", "Model 6")) +
  theme_minimal(base_size = 10)

# Plot confusion matrices
conf_matrices <- function(model_name, p_train, p_test, y_train, y_test) {
  roc_tr <- pROC::roc(y_train, p_train, quiet=TRUE, levels=c(0,1), direction="<")
  thr    <- as.numeric(pROC::coords(roc_tr, x = "best", best.method = "youden")["threshold"])
  
  pred_class_test <- ifelse(p_test >= thr, 1, 0)
  
  cm <- caret::confusionMatrix(
    factor(pred_class_test, levels = c(0, 1)),
    factor(y_test, levels = c(0, 1)), positive='1'
  )
  cm_table <- as.table(cm$table)
  df_cm <- as.data.frame(cm_table)
  df_cm$Model <- model_name
  
return(df_cm)  
}

p_train_list_cm <- list('Model 1' = res_1[[2]], 'Model 2' = res_2[[2]], 'Model 3' = res_3[[2]], 'Model 4' = res_4[[2]], 'Model 5' = res_5[[2]], 'Model 6' = res_6[[2]])
p_test_list_cm  <- list('Model 1' = p_test_1, 'Model 2' = p_test_2, 'Model 3' = p_test_3, 'Model 4' = p_test_4, 'Model 5' = p_test_5, 'Model 6' = p_test_6)

# Apply for all models in the list
cm_list <- lapply(names(p_test_list_cm), function(m) {
                  conf_matrices(m,
                  p_train = p_train_list_cm[[m]],
                  p_test  = p_test_list_cm[[m]],
                  y_train = y_trainValid_all,
                  y_test  = y_test_all)
})

cm_all <- do.call(rbind, cm_list); #cm_all


ggplot(cm_all, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Freq), size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  facet_wrap(~ Model) +
  #labs(title = "Confusion Matrices for Nested Models") +
  theme_minimal(base_size = 12)


# Plot confusion matrices at 50% sensitivity determined in the training set
conf_matrices_50sens <- function(model_name, p_train, p_test, y_train, y_test) {
  
  thr <- thr_50sens(p_train, y_train, target_sens = 0.50)
  
  pred_class_test <- ifelse(p_test >= thr, 1, 0)
  
  cm <- caret::confusionMatrix(
    factor(pred_class_test, levels = c(0, 1)),
    factor(y_test, levels = c(0, 1)), positive='1'
  )
  cm_table <- as.table(cm$table)
  df_cm <- as.data.frame(cm_table)
  df_cm$Model <- model_name
  
  return(df_cm)  
}


cm_list_50sens <- lapply(names(p_test_list_cm), function(m) {
  conf_matrices_50sens(m,
                p_train = p_train_list_cm[[m]],
                p_test  = p_test_list_cm[[m]],
                y_train = y_trainValid_all,
                y_test  = y_test_all)
})

cm_all_50sens <- do.call(rbind, cm_list_50sens)


ggplot(cm_all_50sens, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Freq), size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  facet_wrap(~ Model) +
  #labs(title = "Confusion Matrices for Nested Models") +
  theme_minimal(base_size = 12)

# Evaluate set of predictors separately; each set always on top of age and sex as "null predictors"
# Set 1: full socioeconomic data 
auc_test_1 # already calculated

# Set2:  clinical and family history 
X_trainValid_set2 <- as.matrix(trainValid[, c(predictor_vars_0, predictor_vars_2)])
X_test_set2 <- as.matrix(test[, c(predictor_vars_0, predictor_vars_2)])

set.seed(123)
final_fit_set2 <- cv.glmnet(X_trainValid_set2, y_trainValid_all,    
                         family = "binomial",
                         alpha = 0.5,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL, 
                         standardize = TRUE)

p_test_set2 <- as.numeric(predict(final_fit_set2, newx = X_test_set2, s = "lambda.min", type = "response"))
roc_test_set2 <- pROC::roc(response = y_test_all,
                        predictor = p_test_set2,
                        levels = c(0, 1),      
                        direction = "<")       

# Set 3:  health and lifestyle factors 
X_trainValid_set3 <- as.matrix(trainValid[, c(predictor_vars_0, predictor_vars_3)])
X_test_set3 <- as.matrix(test[, c(predictor_vars_0, predictor_vars_3)])

set.seed(123)
final_fit_set3 <- cv.glmnet(X_trainValid_set3, y_trainValid_all,    
                         family = "binomial",
                         alpha = 0.5,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL, 
                         standardize = TRUE)

p_test_set3 <- as.numeric(predict(final_fit_set3, newx = X_test_set3, s = "lambda.min", type = "response"))
roc_test_set3 <- pROC::roc(response = y_test_all,
                        predictor = p_test_set3,
                        levels = c(0, 1),      
                        direction = "<")      

# Set 4: mental health symptoms 
X_trainValid_set4 <- as.matrix(trainValid[, c(predictor_vars_0, predictor_vars_4)])
X_test_set4 <- as.matrix(test[, c(predictor_vars_0, predictor_vars_4)])

set.seed(123)
final_fit_set4 <- cv.glmnet(X_trainValid_set4, y_trainValid_all,    
                         family = "binomial",
                         alpha = 0.5,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL, 
                         standardize = TRUE)

p_test_set4 <- as.numeric(predict(final_fit_set4, newx = X_test_set4, s = "lambda.min", type = "response"))
roc_test_set4 <- pROC::roc(response = y_test_all,
                        predictor = p_test_set4,
                        levels = c(0, 1),      
                        direction = "<")       

# Set 5: psychosocial domain 
X_trainValid_set5 <- as.matrix(trainValid[, c(predictor_vars_0, predictor_vars_5)])
X_test_set5 <- as.matrix(test[, c(predictor_vars_0, predictor_vars_5)])

set.seed(123)
final_fit_set5 <- cv.glmnet(X_trainValid_set5, y_trainValid_all,    
                         family = "binomial",
                         alpha = 0.5,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL, 
                         standardize = TRUE)

p_test_set5 <- as.numeric(predict(final_fit_set5, newx = X_test_set5, s = "lambda.min", type = "response"))
roc_test_set5 <- pROC::roc(response = y_test_all,
                        predictor = p_test_set5,
                        levels = c(0, 1),      
                        direction = "<")       
# Set 6: PRSs 
X_trainValid_set6 <- as.matrix(trainValid[, c(predictor_vars_0, predictor_vars_6)])
X_test_set6 <- as.matrix(test[, c(predictor_vars_0, predictor_vars_6)])

set.seed(123)
final_fit_set6 <- cv.glmnet(X_trainValid_set6, y_trainValid_all,    
                         family = "binomial",
                         alpha = 0.5,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL, 
                         standardize = TRUE)

p_test_set6 <- as.numeric(predict(final_fit_set6, newx = X_test_set6, s = "lambda.min", type = "response"))
roc_test_set6 <- pROC::roc(response = y_test_all,
                        predictor = p_test_set6,
                        levels = c(0, 1),      
                        direction = "<")       

# Test AUCs for separate sets, bootstrap
preds_sets <- list(p_test_0, p_test_1, p_test_set2, p_test_set3, p_test_set4, p_test_set5, p_test_set6)

results_sets <- lapply(seq_along(preds_sets), function(i) {
  aucs <- boot_auc(preds_sets[[i]], y_test_all, nboot = 1000)
  roc_test <- pROC::roc(response = y_test_all, predictor = preds_sets[[i]], levels = c(0, 1), direction = "<")
  auc_hat <- as.numeric(pROC::auc(roc_test))
  
  tibble(
    set   = i-1,                         
    auc_hat = auc_hat,
    ci_low  = quantile(aucs, 0.025),
    ci_high = quantile(aucs, 0.975)
  )
})

df_results_sets <- bind_rows(results_sets)
write.csv(df_results_sets, 'auc_bootstrap_sets.csv')

# Delta AUCs compared to Set0 
preds_sets <- list(p_test_1, p_test_set2, p_test_set3, p_test_set4, p_test_set5, p_test_set6)

results_delta_auc <- lapply(seq_along(preds_sets), function(i) {
  deltas <- boot_delta_auc(p_test_0, preds_sets[[i]], y_test_all, nboot = 1000, seed=123+i)
  roc0 <- pROC::roc(y_test_all, p_test_0, levels=c(0,1), direction="<", quiet=TRUE)
  auc0 <- as.numeric(pROC::auc(roc0))
  roc1 <- pROC::roc(y_test_all, preds_sets[[i]], levels=c(0,1), direction="<", quiet=TRUE)
  auc1 <- as.numeric(pROC::auc(roc1))
  
  tibble(
    model_1 = 0,  
    model_2 = i,
    auc_2vs1  = auc1 - auc0,
    ci_low  = quantile(deltas, 0.025),
    ci_high = quantile(deltas, 0.975)
  )
})
df_results_delta_auc <- bind_rows(results_delta_auc)
write.csv(df_results_delta_auc, 'deltaAuc_vsSet0.csv')


# Plot AUCs from models together 
auc_test_boot <- read.csv('auc_test_bootstrap.csv')
auc_test_boot$model_name <- c('Model 0', 'Model 1', 'Model 2', 'Model 3', 'Model 4', 'Model 5', 'Model 6')

ggplot(auc_test_boot, aes(x = model_name, y = auc_hat, color = model_name)) +
  geom_errorbar(aes(ymin = ci_low, ymax = ci_high), width = 0.1, linewidth = 0.8) +
  geom_point(size = 4) +
  scale_color_hue() +
  geom_hline(yintercept = 0.5, linetype = "dashed", color = "grey40") +
  scale_y_continuous(limits = c(0.5, 0.8), breaks = seq(0.5, 1.0, 0.1)) +
  labs(
    x = NULL,
    y = "Test AUC (95% CI)",
    color = "Model"
  ) +
  theme_minimal() +
  theme(
    legend.position = "none",       
    axis.text.x = element_text(angle = 30, hjust = 1)  
  )

# Plot AUCs from sets together 
auc_sets_test_boot <- read.csv('auc_bootstrap_sets.csv')
auc_sets_test_boot$set_name <- c('Set 0', 'Set 1', 'Set 2', 'Set 3', 'Set 4', 'Set 5', 'Set 6')

ggplot(auc_sets_test_boot, aes(x = set_name, y = auc_hat, color = set_name)) +
  geom_errorbar(aes(ymin = ci_low, ymax = ci_high), width = 0.1, linewidth = 0.8) +
  geom_point(size = 4) +
  geom_hline(yintercept = 0.5, linetype = "dashed", color = "grey40") +
  scale_y_continuous(limits = c(0.5, 0.8), breaks = seq(0.5, 1.0, 0.1)) +
  labs(
    x = NULL,
    y = "Test AUC (95% CI)",
    color = "Set"
  ) +
  theme_minimal() +
  theme(
    legend.position = "none",       
    axis.text.x = element_text(angle = 30, hjust = 1)  # tilt labels if long names
  )

# Permutation testing for model 6
B <- 1000
set.seed(42)    

foldid_perm <- make_foldid(y_trainValid_all, k = 10, seed = 999)

perms <- replicate(B, {
  y_perm <- sample(y_trainValid_all)
  
  final_fit_perm <- cv.glmnet(X_trainValid_6, as.numeric(y_perm),    
                           family = "binomial",
                           alpha = 0.5,
                           type.measure = "auc",
                           nfolds = 10,
                           weights = NULL,
                           standardize = TRUE,
                           foldid = foldid_perm)
  
  p_test_perm <- as.numeric(predict(final_fit_perm, newx = X_test_6, s = "lambda.min", type = "response"))
  roc_test_perm <- pROC::roc(response = y_test_all,
                          predictor = p_test_perm,
                          levels = c(0, 1),      
                          direction = "<")       
  as.numeric(pROC::auc(roc_test_perm))
})

pval <- (sum(perms >= as.numeric(auc_test_6)) + 1) / (B + 1); pval

# Predictors single and pairwise
trainValid_notGen <- read.csv('trainValid_noGenetics.csv')  # load a training set not restricted to those with PGSs

y_trainValid_notGen <- as.numeric(trainValid_notGen$F_mood)
stopifnot(all(y_trainValid_notGen %in% c(0L, 1L)))

moba_list <- c(predictor_vars_3, predictor_vars_4, predictor_vars_5)   # relevant predictors
pred_pairs <- combn(moba_list, 2, simplify = FALSE)

set.seed(123); foldid <- createFolds(y_trainValid_notGen, k = 10, list = FALSE)  

# Fit cv.glmnet for each single predictor
fit_single <- function(pred, trainValid, foldid, alpha = 0.5) {
  pred <- append(pred, c('age', 'sex'))
  X_train <- as.matrix(trainValid[, pred, drop = FALSE])
  y_train <- as.numeric(trainValid$F_mood)
  
  cv_1 <- cv.glmnet(
    X_train, y_train,
    alpha = alpha,
    foldid = foldid,
    type.measure = "auc",
    standardize = TRUE,
    family='binomial', keep=TRUE
  )
  idx_min_1 <- which.min(abs(cv_1$lambda - cv_1$lambda.min))
  oof_1 <- cv_1$fit.preval[, idx_min_1]              
  roc_obj_1 <- pROC::roc(response = y_train,
                         predictor = oof_1,
                         levels = c(0, 1),      
                         direction = "<")       
  auc_pooled_1 <- pROC::auc(roc_obj_1)
  
  tibble(
    pred_1 = pred[1],
    auc_single = as.numeric(auc_pooled_1)
  )
}

# Fit on all predictors
results_single <- lapply(moba_list, function(pred) {
  fit_single(pred, trainValid=trainValid_notGen, foldid=foldid, alpha = 0.5)
})
combined_results_single <- bind_rows(results_single)
write.csv(combined_results_single, "results_pred_single.csv", row.names = FALSE)

# Fit cv.glmnet for each pair of predictors
fit_pair <- function(pair, trainValid, foldid, alpha = 0.5) {
  pair <- append(pair, c('age', 'sex'))
  X_train <- as.matrix(trainValid[, pair, drop = FALSE])
  y_train <- as.numeric(trainValid$F_mood)
  
  cv_2 <- cv.glmnet(
    X_train, y_train,
    alpha = alpha,
    foldid = foldid,
    type.measure = "auc",
    standardize = TRUE,
    family='binomial', keep=TRUE
  )

    idx_min_2 <- which.min(abs(cv_2$lambda - cv_2$lambda.min))
  oof_2 <- cv_2$fit.preval[, idx_min_2]              
  roc_obj_2 <- pROC::roc(response = y_train,
                         predictor = oof_2,
                         levels = c(0, 1),      
                         direction = "<")       
  auc_pooled_2 <- pROC::auc(roc_obj_2)
  
  tibble(
    pred_1 = pair[1],
    pred_2 = pair[2],
    auc_pair = as.numeric(auc_pooled_2)
  )
}

# Fit on all pairs
results_pairs <- lapply(pred_pairs, function(pair) {
  fit_pair(pair, trainValid=trainValid_notGen, foldid=foldid, alpha = 0.5)
})
combined_results_pairs <- bind_rows(results_pairs)
write.csv(combined_results_pairs, "results_pred_pairs.csv", row.names = FALSE)

# Fit cv.glmnet on triplets and pairs
# Make triplets, best scores identified according to their training performance (see manuscript text)
best_scores <- c('sleep_score', 'social_score', 'anx_score', 'joy_score', 'ipip_stab', 'scl_score',
                 'smfq_score', 'swlc_score', 'rses_score', 'food_score')  

# Best "partners" for each of the best predictors (see manuscript text)
best_pairs_rev <- list(c('sleep_score', 'smfq_score'), c('sleep_score', 'swlc_score'), c('sleep_score', 'scl_score'),
                       c('sleep_score','rses_score'), c('sleep_score','ipip_stab'), c('sleep_score','social_score'),
                       c('sleep_score', 'anx_score'),
                       c('anx_score','scl_score'), c('anx_score','swlc_score'), c('anx_score','ipip_stab'),
                       c('food_score','scl_score'), c('food_score','rses_score'), c('food_score','joy_score'), c('food_score','social_score'),
                       c('food_score','swlc_score'), c('food_score','ipip_stab'), 
                       c('joy_score','ipip_stab'), c('social_score','ipip_stab'))

fit_triplet_pair <- function(trainValid, p, foldid, alpha = 0.5) {
  base_vars <- c('age', 'sex')
  pair_raw <- p[1:2]
  trip_raw <- p[1:3]
  pair_vars <- unique(c(pair_raw, base_vars))
  trip_vars <- unique(c(trip_raw, base_vars))
  
  X_2 <- as.matrix(trainValid[, pair_vars, drop = FALSE])
  X_3 <- as.matrix(trainValid[, trip_vars, drop = FALSE])
  y_train <- as.numeric(trainValid$F_mood)
  
  cv_3 <- cv.glmnet(X_3, y_train, family = "binomial",
                   type.measure = "auc", alpha = alpha, foldid = foldid, keep=TRUE)
  
  cv_2 <- cv.glmnet(X_2, y_train, family = "binomial",
                   type.measure = "auc", alpha = alpha, foldid = foldid, keep=TRUE)
  
  idx_min_3 <- which.min(abs(cv_3$lambda - cv_3$lambda.min))
  oof_3 <- cv_3$fit.preval[, idx_min_3]              
  roc_obj_3 <- pROC::roc(response = y_train,
                         predictor = oof_3,
                         levels = c(0, 1),      
                         direction = "<")       
  auc_pooled_3 <- pROC::auc(roc_obj_3)
  
  idx_min_2 <- which.min(abs(cv_2$lambda - cv_2$lambda.min))
  oof_2 <- cv_2$fit.preval[, idx_min_2]              
  roc_obj_2 <- pROC::roc(response = y_train,
                         predictor = oof_2,
                         levels = c(0, 1),      
                         direction = "<")       
  auc_pooled_2 <- pROC::auc(roc_obj_2)
  pval <- pROC::roc.test(roc_obj_2, roc_obj_3)$p.value

  tibble(
    pred_1 = p[1],
    pred_2 = p[2],
    pred_3 = p[3],
    auc_triplet = as.numeric(auc_pooled_3),
    auc_pair = as.numeric(auc_pooled_2),
    pval = pval
  )
}


triplets <- unlist(
  lapply(best_pairs_rev, function(p) lapply(setdiff(moba_list, p), function(o) c(p, o))),
  recursive = FALSE
)

keys <- vapply(triplets, function(x) paste(sort(x), collapse = "|"), character(1))
triplets_unique <- triplets[!duplicated(keys)]; length(triplets_unique)

# Fit on all triplets
n_total <- length(triplets_unique)
i <- 0
results_triplets_unique <- lapply(triplets_unique, function(triplet) {
  i <<- i + 1                                                             # <<- to update i outside the function
  cat("Fitting triplet", i, "of", length(triplets_unique), "\n")
  fit_triplet_pair(p=triplet, trainValid=trainValid_notGen, foldid=foldid, alpha = 0.5)
})
combined_results_triplets_unique <- bind_rows(results_triplets_unique)
write.csv(combined_results_triplets_unique, "results_triplets_unique.csv", row.names = FALSE)

# Estimate chosen models on the test set (see manuscript for details)
pred_best_set1 <- c('scl_score', 'sleep_score', 'trening')
pred_best_set2 <- c('social_score', 'ipip_stab', 'swlc_score')
pred_best_set3_rev <- c('food_score', 'joy_score', 'anx_score')
pred_best_set4 <- c('food_score', 'scl_score', 'trening')
pred_best_set5 <- c('anx_score', 'swlc_score', 'ipip_stab')
pred_best_set6_rev <- c('sleep_score', 'smfq_score', 'social_score')

# Set 1
X_trainValid_best_set1 <- as.matrix(trainValid_notGen[, c(predictor_vars_0, pred_best_set1)])   # always with age and sex as predictors
X_test_best_set1 <- as.matrix(test[, c(predictor_vars_0, pred_best_set1)])

set.seed(123)
final_fit_best_set1 <- cv.glmnet(X_trainValid_best_set1, y_trainValid_notGen,    
                            family = "binomial",
                            alpha = 0.5,
                            type.measure = "auc",
                            nfolds = 10,
                            weights = NULL, 
                            standardize = TRUE)

p_test_best_set1 <- as.numeric(predict(final_fit_best_set1, newx = X_test_best_set1, s = "lambda.min", type = "response"))
roc_test_best_set1 <- pROC::roc(response = y_test_all,
                           predictor = p_test_best_set1,
                           levels = c(0, 1),     
                           direction = "<")       
# Set 2
X_trainValid_best_set2 <- as.matrix(trainValid_notGen[, c(predictor_vars_0, pred_best_set2)])   
X_test_best_set2 <- as.matrix(test[, c(predictor_vars_0, pred_best_set2)])

set.seed(123)
final_fit_best_set2 <- cv.glmnet(X_trainValid_best_set2, y_trainValid_notGen,    
                                 family = "binomial",
                                 alpha = 0.5,
                                 type.measure = "auc",
                                 nfolds = 10,
                                 weights = NULL, 
                                 standardize = TRUE)

p_test_best_set2 <- as.numeric(predict(final_fit_best_set2, newx = X_test_best_set2, s = "lambda.min", type = "response"))
roc_test_best_set2 <- pROC::roc(response = y_test_all,
                                predictor = p_test_best_set2,
                                levels = c(0, 1),      
                                direction = "<")       
# Set 3
X_trainValid_best_set3 <- as.matrix(trainValid_notGen[, c(predictor_vars_0, pred_best_set3_rev)])  
X_test_best_set3 <- as.matrix(test[, c(predictor_vars_0, pred_best_set3_rev)])

set.seed(123)
final_fit_best_set3 <- cv.glmnet(X_trainValid_best_set3, y_trainValid_notGen,    
                                 family = "binomial",
                                 alpha = 0.5,
                                 type.measure = "auc",
                                 nfolds = 10,
                                 weights = NULL, 
                                 standardize = TRUE)

# Calculate AUC on the hold-out test set
p_test_best_set3 <- as.numeric(predict(final_fit_best_set3, newx = X_test_best_set3, s = "lambda.min", type = "response"))
roc_test_best_set3 <- pROC::roc(response = y_test_all,
                                predictor = p_test_best_set3,
                                levels = c(0, 1),      # ensure correct ordering
                                direction = "<")       # "<" means higher probs -> class 1
auc_test_best_set3 <- pROC::auc(roc_test_best_set3); auc_test_best_set3

# Set 4
X_trainValid_best_set4 <- as.matrix(trainValid_notGen[, c(predictor_vars_0, pred_best_set4)])   
X_test_best_set4 <- as.matrix(test[, c(predictor_vars_0, pred_best_set4)])

set.seed(123)
final_fit_best_set4 <- cv.glmnet(X_trainValid_best_set4, y_trainValid_notGen,    
                                 family = "binomial",
                                 alpha = 0.5,
                                 type.measure = "auc",
                                 nfolds = 10,
                                 weights = NULL, 
                                 standardize = TRUE)

p_test_best_set4 <- as.numeric(predict(final_fit_best_set4, newx = X_test_best_set4, s = "lambda.min", type = "response"))
roc_test_best_set4 <- pROC::roc(response = y_test_all,
                                predictor = p_test_best_set4,
                                levels = c(0, 1),      
                                direction = "<")       

# Set 5
X_trainValid_best_set5 <- as.matrix(trainValid_notGen[, c(predictor_vars_0, pred_best_set5)])   
X_test_best_set5 <- as.matrix(test[, c(predictor_vars_0, pred_best_set5)])

set.seed(123)
final_fit_best_set5 <- cv.glmnet(X_trainValid_best_set5, y_trainValid_notGen,    
                                 family = "binomial",
                                 alpha = 0.5,
                                 type.measure = "auc",
                                 nfolds = 10,
                                 weights = NULL, 
                                 standardize = TRUE)

p_test_best_set5 <- as.numeric(predict(final_fit_best_set5, newx = X_test_best_set5, s = "lambda.min", type = "response"))
roc_test_best_set5 <- pROC::roc(response = y_test_all,
                                predictor = p_test_best_set5,
                                levels = c(0, 1),      
                                direction = "<")       

# Set 6
X_trainValid_best_set6 <- as.matrix(trainValid_notGen[, c(predictor_vars_0, pred_best_set6_rev)])   
X_test_best_set6 <- as.matrix(test[, c(predictor_vars_0, pred_best_set6_rev)])

set.seed(123)
final_fit_best_set6 <- cv.glmnet(X_trainValid_best_set6, y_trainValid_notGen,    
                                 family = "binomial",
                                 alpha = 0.5,
                                 type.measure = "auc",
                                 nfolds = 10,
                                 weights = NULL, 
                                 standardize = TRUE)

p_test_best_set6 <- as.numeric(predict(final_fit_best_set6, newx = X_test_best_set6, s = "lambda.min", type = "response"))
roc_test_best_set6 <- pROC::roc(response = y_test_all,
                                predictor = p_test_best_set6,
                                levels = c(0, 1),      
                                direction = "<")       

# AUC for triplet models in the test set - bootstrap
preds_best_triplets <- list(p_test_best_set1, p_test_best_set2, p_test_best_set3, p_test_best_set4, p_test_best_set5, p_test_best_set6)

results_best_triplets <- lapply(seq_along(preds_best_triplets), function(i) {
  aucs <- boot_auc(preds_best_triplets[[i]], y_test_all, nboot = 1000, seed=123+i)
  roc_test <- pROC::roc(response = y_test_all, predictor = preds_best_triplets[[i]], levels = c(0, 1), quiet=TRUE, direction = "<")
  auc_hat <- as.numeric(pROC::auc(roc_test))
  
  tibble(
    model   = i,                         
    auc_hat  = auc_hat,
    ci_low  = quantile(aucs, 0.025),
    ci_high = quantile(aucs, 0.975)
  )
})

df_best_triplets <- bind_rows(results_best_triplets)
write.csv(df_best_triplets, 'auc_bootstrap_best_triplets.csv')

# Odds ratios - best triplets
results_or_triplets <- lapply(seq_along(preds_best_triplets), function(i) {
  ors <- boot_or_vec(y_test_all, preds_best_triplets[[i]], nboot = 1000, seed = 123+i)
  ors$model <- i
  ors <- ors[, c("model", "contrast", "OR", "CI_low", "CI_high")]
  ors
})

df_results_or_triplets <- bind_rows(results_or_triplets)
write.csv(df_results_or_triplets, "or_bootstrap_triplets_test.csv", row.names = FALSE)

#Triplets - visualization 
triplets_res <- read.csv("results_triplets_unique.csv")

# Scatterplot (AUC_pair vs AUC_triplet)
ggplot(triplets_res, aes(x = auc_pair, y = auc_triplet, color = delta_auc)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  geom_point(alpha = 0.8) +
  scale_color_viridis_c(name = "Delta AUC (triplet vs. pair)") +
  labs(x = "AUC (pair)", y = "AUC (triplet)") +
       #title = "Triplet vs pair performance") +
  theme_minimal(base_size = 12)

ggplot(triplets_res, aes(x = auc_pair, y = delta_auc, color = delta_auc)) +
  geom_point(alpha = 0.7) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  labs(
    x = "Baseline AUC (pair model)",
    y = "Delta AUC (triplet ??? pair)"
    #title = "Incremental discrimination after adding third predictor"
  ) +
  theme_minimal()


### SENSITVITY ANALYSES ###
# LOO for health regions, done for the model 6 (full model)
trainValid_reg123 <- read.csv('trainValid_noStand_reg123.csv')  
trainValid_reg124 <- read.csv('trainValid_noStand_reg124.csv')  
trainValid_reg234 <- read.csv('trainValid_noStand_reg234.csv')  
trainValid_reg134 <- read.csv('trainValid_noStand_reg134.csv')  

test_reg2 <- read.csv('test_noStand_reg2.csv')
test_reg3 <- read.csv('test_noStand_reg3.csv')
test_reg4 <- read.csv('test_noStand_reg4.csv')
test_reg1 <- read.csv('test_noStand_reg1.csv')

# Pre-residualize PRS for all sets
# Region 2 as test
lm.anx.train_reg134 = lm(ANX_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid_reg134, na.action = na.exclude)
lm.mdd.train_reg134 = lm(MDD_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid_reg134, na.action = na.exclude)
lm.ptsd.train_reg134 = lm(PTSD_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid_reg134, na.action = na.exclude)

trainValid_reg134$ANX_PRS_res = residuals(lm.anx.train_reg134)
trainValid_reg134$MDD_PRS_res = residuals(lm.mdd.train_reg134)
trainValid_reg134$PTSD_PRS_res = residuals(lm.ptsd.train_reg134)

test_reg2$ANX_PRS_res = test_reg2$ANX_PRS - predict(lm.anx.train_reg134, newdata=test_reg2)
test_reg2$MDD_PRS_res = test_reg2$MDD_PRS - predict(lm.mdd.train_reg134, newdata=test_reg2)
test_reg2$PTSD_PRS_res = test_reg2$PTSD_PRS - predict(lm.ptsd.train_reg134, newdata=test_reg2)

# Region 3 as test
lm.anx.train_reg124 = lm(ANX_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid_reg124, na.action = na.exclude)
lm.mdd.train_reg124 = lm(MDD_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid_reg124, na.action = na.exclude)
lm.ptsd.train_reg124 = lm(PTSD_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid_reg124, na.action = na.exclude)

trainValid_reg124$ANX_PRS_res = residuals(lm.anx.train_reg124)
trainValid_reg124$MDD_PRS_res = residuals(lm.mdd.train_reg124)
trainValid_reg124$PTSD_PRS_res = residuals(lm.ptsd.train_reg124)

test_reg3$ANX_PRS_res = test_reg3$ANX_PRS - predict(lm.anx.train_reg124, newdata=test_reg3)
test_reg3$MDD_PRS_res = test_reg3$MDD_PRS - predict(lm.mdd.train_reg124, newdata=test_reg3)
test_reg3$PTSD_PRS_res = test_reg3$PTSD_PRS - predict(lm.ptsd.train_reg124, newdata=test_reg3)

# Region 4 as test
lm.anx.train_reg123 = lm(ANX_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid_reg123, na.action = na.exclude)
lm.mdd.train_reg123 = lm(MDD_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid_reg123, na.action = na.exclude)
lm.ptsd.train_reg123 = lm(PTSD_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid_reg123, na.action = na.exclude)

trainValid_reg123$ANX_PRS_res = residuals(lm.anx.train_reg123)
trainValid_reg123$MDD_PRS_res = residuals(lm.mdd.train_reg123)
trainValid_reg123$PTSD_PRS_res = residuals(lm.ptsd.train_reg123)

test_reg4$ANX_PRS_res = test_reg4$ANX_PRS - predict(lm.anx.train_reg123, newdata=test_reg4)
test_reg4$MDD_PRS_res = test_reg4$MDD_PRS - predict(lm.mdd.train_reg123, newdata=test_reg4)
test_reg4$PTSD_PRS_res = test_reg4$PTSD_PRS - predict(lm.ptsd.train_reg123, newdata=test_reg4)

# Region 1 as test
lm.anx.train_reg234 = lm(ANX_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid_reg234, na.action = na.exclude)
lm.mdd.train_reg234 = lm(MDD_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid_reg234, na.action = na.exclude)
lm.ptsd.train_reg234 = lm(PTSD_PRS ~ PC1 + PC2 + PC3 + PC4 + PC5 + PC6 + PC7 + PC8 + PC9 + PC10 + factor(genotyping_batch), data = trainValid_reg234, na.action = na.exclude)

trainValid_reg234$ANX_PRS_res = residuals(lm.anx.train_reg234)
trainValid_reg234$MDD_PRS_res = residuals(lm.mdd.train_reg234)
trainValid_reg234$PTSD_PRS_res = residuals(lm.ptsd.train_reg234)

test_reg1$ANX_PRS_res = test_reg1$ANX_PRS - predict(lm.anx.train_reg234, newdata=test_reg1)
test_reg1$MDD_PRS_res = test_reg1$MDD_PRS - predict(lm.mdd.train_reg234, newdata=test_reg1)
test_reg1$PTSD_PRS_res = test_reg1$PTSD_PRS - predict(lm.ptsd.train_reg234, newdata=test_reg1)

## Fitting models 
y_trainValid_reg123 <- as.numeric(trainValid_reg123$F_mood); stopifnot(all(y_trainValid_reg123 %in% c(0L, 1L)))
y_trainValid_reg124 <- as.numeric(trainValid_reg124$F_mood); stopifnot(all(trainValid_reg124 %in% c(0L, 1L)))
y_trainValid_reg134 <- as.numeric(trainValid_reg134$F_mood); stopifnot(all(y_trainValid_reg134 %in% c(0L, 1L)))
y_trainValid_reg234 <- as.numeric(trainValid_reg234$F_mood); stopifnot(all(y_trainValid_reg234 %in% c(0L, 1L)))

y_test_reg2 <- as.numeric(test_reg2$F_mood); stopifnot(all(y_test_reg2 %in% c(0L, 1L)))
y_test_reg3 <- as.numeric(test_reg3$F_mood); stopifnot(all(y_test_reg3 %in% c(0L, 1L)))
y_test_reg4 <- as.numeric(test_reg4$F_mood); stopifnot(all(y_test_reg4 %in% c(0L, 1L)))
y_test_reg1 <- as.numeric(test_reg1$F_mood); stopifnot(all(y_test_reg1 %in% c(0L, 1L)))


X_trainValid_reg123 <- as.matrix(trainValid_reg123[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, 
                                                       predictor_vars_4, predictor_vars_5, predictor_vars_6)])
X_trainValid_reg124 <- as.matrix(trainValid_reg124[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, 
                                                       predictor_vars_4, predictor_vars_5, predictor_vars_6)])
X_trainValid_reg134 <- as.matrix(trainValid_reg134[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, 
                                                       predictor_vars_4, predictor_vars_5, predictor_vars_6)])
X_trainValid_reg234 <- as.matrix(trainValid_reg234[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, 
                                                       predictor_vars_4, predictor_vars_5, predictor_vars_6)])

X_test_reg2 <- as.matrix(test_reg2[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, 
                                       predictor_vars_4, predictor_vars_5, predictor_vars_6)])
X_test_reg3 <- as.matrix(test_reg3[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, 
                                       predictor_vars_4, predictor_vars_5, predictor_vars_6)])
X_test_reg4 <- as.matrix(test_reg4[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, 
                                       predictor_vars_4, predictor_vars_5, predictor_vars_6)])
X_test_reg1 <- as.matrix(test_reg1[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, 
                                       predictor_vars_4, predictor_vars_5, predictor_vars_6)])

set.seed(123); outer_folds_reg123 <- createFolds(y_trainValid_reg123, k = k_folds, list = TRUE, returnTrain = TRUE)      
set.seed(123); outer_folds_reg124 <- createFolds(y_trainValid_reg124, k = k_folds, list = TRUE, returnTrain = TRUE) 
set.seed(123); outer_folds_reg134 <- createFolds(y_trainValid_reg134, k = k_folds, list = TRUE, returnTrain = TRUE) 
set.seed(123); outer_folds_reg234 <- createFolds(y_trainValid_reg234, k = k_folds, list = TRUE, returnTrain = TRUE) 

set.seed(123)
final_fit_reg2 <- cv.glmnet(X_trainValid_reg134, y_trainValid_reg134,    
                         family = "binomial",
                         alpha = 0.5,
                         type.measure = "auc",
                         nfolds = 10,
                         weights = NULL, 
                         standardize = TRUE)

p_test_reg2 <- as.numeric(predict(final_fit_reg2, newx = X_test_reg2, s = "lambda.min", type = "response"))
roc_obj_reg2 <- pROC::roc(response = y_test_reg2,
                 predictor = p_test_reg2,
                 levels = c(0, 1),      
                 direction = "<")       

# Region 3 as test
set.seed(123)
final_fit_reg3 <- cv.glmnet(X_trainValid_reg124, y_trainValid_reg124,    
                            family = "binomial",
                            alpha = 0.5,
                            type.measure = "auc",
                            nfolds = 10,
                            weights = NULL, 
                            standardize = TRUE)

p_test_reg3 <- as.numeric(predict(final_fit_reg3, newx = X_test_reg3, s = "lambda.min", type = "response"))
roc_obj_reg3 <- pROC::roc(response = y_test_reg3,
                          predictor = p_test_reg3,
                          levels = c(0, 1),      
                          direction = "<")       

# Region 4 as test
set.seed(123)
final_fit_reg4 <- cv.glmnet(X_trainValid_reg123, y_trainValid_reg123,    
                            family = "binomial",
                            alpha = 0.5,
                            type.measure = "auc",
                            nfolds = 10,
                            weights = NULL, 
                            standardize = TRUE)

p_test_reg4 <- as.numeric(predict(final_fit_reg4, newx = X_test_reg4, s = "lambda.min", type = "response"))
roc_obj_reg4 <- pROC::roc(response = y_test_reg4,
                    predictor = p_test_reg4,
                    levels = c(0, 1),      
                    direction = "<")       
auc_test_reg4 <- pROC::auc(roc_obj_reg4); auc_test_reg4

# Region 1 as test
set.seed(123)
final_fit_reg1 <- cv.glmnet(X_trainValid_reg234, y_trainValid_reg234,    
                            family = "binomial",
                            alpha = 0.5,
                            type.measure = "auc",
                            nfolds = 10,
                            weights = NULL, 
                            standardize = TRUE)

p_test_reg1 <- as.numeric(predict(final_fit_reg1, newx = X_test_reg1, s = "lambda.min", type = "response"))
roc_obj_reg1 <- pROC::roc(response = y_test_reg1,
                    predictor = p_test_reg1,
                    levels = c(0, 1),      
                    direction = "<")       


# Test AUCs for separate regions, bootstrap
preds_regs <- list(p_test_reg1, p_test_reg2, p_test_reg3, p_test_reg4)
test_regs <- list(y_test_reg1, y_test_reg2, y_test_reg3, y_test_reg4)
reg_asTest <- c('reg1_asTest','reg2_asTest','reg3_asTest','reg4_asTest')

results_regs <- lapply(seq_along(preds_regs), function(i) {
  aucs <- boot_auc(preds_regs[[i]], test_regs[[i]], nboot = 1000, seed=123+i)
  roc_test <- pROC::roc(response = test_regs[[i]], predictor = preds_regs[[i]], levels = c(0, 1), direction = "<")
  auc_hat <- as.numeric(pROC::auc(roc_test))
    
  tibble(
    model   = reg_asTest[i],                        
    auc_hat = auc_hat,
    ci_low  = quantile(aucs, 0.025),
    ci_high = quantile(aucs, 0.975)
  )
})

df_results_regs <- bind_rows(results_regs)
write.csv(df_results_regs, 'auc_bootstrap_regions_test.csv')

# Calibration
stopifnot(length(p_test_6) == length(y_test_all))
brier_model <- mean((p_test_6 - y_test_all)^2); brier_model
p_outcome <- mean(test$F_mood == 1)
brier_null <- p_outcome*(1-p_outcome); brier_null
scaled_brier = 1 - (brier_model/brier_null); scaled_brier

# helper
logit <- function(p, eps = 1e-15) {
  p <- pmin(pmax(p, eps), 1 - eps)
  log(p / (1 - p))
}
lp_test_6 <- logit(p_test_6)

# Check if predictions are systematically too high/too low
fit_cal_int <- glm(y_test_all ~ 1, family = binomial(), offset = lp_test_6)
cal_intercept <- coef(fit_cal_int)[1]
cal_intercept

# check whether predictions are too extreme (slope<1) or too timid (slope>1)
fit_cal_slope <- glm(y_test_all ~ lp_test_6, family = binomial())
cal_slope <- coef(fit_cal_slope)[2]
cal_slope

ci_slope <- confint.default(fit_cal_slope)["lp_test_6", ]
ci_intercept <- confint.default(fit_cal_int)[1, ]
ci_intercept; ci_slope

cal_df <- tibble(
  metric = c("calibration_intercept", "calibration_slope", "brier_score"),
  estimate = c(cal_intercept, cal_slope, brier),
  ci_low = c(ci_intercept[1], ci_slope[1], NA_real_),
  ci_high = c(ci_intercept[2], ci_slope[2], NA_real_)
)

cal_df

# Calibration plot
# Create deciles
q <- quantile(p_test_6, probs = seq(0, 1, 0.1), na.rm = TRUE)
# Make breaks strictly increasing (in case of ties)
q <- unique(q)
if (length(q) < 3) stop("Too many ties in predictions to form bins.")

bin <- cut(p_test_6, breaks = q, include.lowest = TRUE)

cal_temp_df <- aggregate(
  cbind(p_test_6, y_test_all) ~ bin,
  FUN = function(x) c(mean = mean(x), n = length(x))
)
cal_temp_df

# Unpack aggregate results
pred_mean <- cal_temp_df$p_test_6[, "mean"]
n_bin     <- cal_temp_df$p_test_6[, "n"]
obs_mean  <- cal_temp_df$y_test_all[, "mean"]

# Binomial 95% CI for observed proportions (Wilson via prop.test)
obs_ci <- t(mapply(function(k, n) prop.test(k, n)$conf.int,
                   k = round(obs_mean * n_bin), n = n_bin))
colnames(obs_ci) <- c("obs_low", "obs_high")

cal_plot_df <- data.frame(
  bin = cal_temp_df$bin,
  n = n_bin,
  pred = pred_mean,
  obs = obs_mean,
  obs_low = obs_ci[, "obs_low"],
  obs_high = obs_ci[, "obs_high"]
)

cal_plot_df

# plot
plot(cal_plot_df$pred, cal_plot_df$obs,
     xlim = c(0, max(cal_plot_df$pred, cal_plot_df$obs)),
     ylim = c(0, 0.3),
     xlab = "Mean predicted risk (bin)",
     ylab = "Observed event proportion (bin)",
     pch = 16)

abline(0, 1, lty = 2)

# Add CI bars for observed
arrows(cal_plot_df$pred, cal_plot_df$obs_low,
       cal_plot_df$pred, cal_plot_df$obs_high,
       angle = 90, code = 3, length = 0.05)


# Imputation of questionnaire mean scores 
df_full <- read.csv('training_miss.csv')  # training dataframe with missing values
init <- mice(df_full, maxit = 0, printFlag = FALSE)

# List all ID-type variables
id_vars <- c('PREG_ID_2445','ID','BARN_NR','M_ID_2445','F_ID_2445')

meth <- init$method
pred <- init$predictorMatrix
pred[, id_vars] <- 0  
pred[id_vars, ] <- 0  

imp <- mice(
  df_full,
  m = 1,
  maxit = 20,
  method = meth,
  predictorMatrix = pred,
  seed = 123
)

df_imp1 <- complete(imp, 1)
write.csv(df_imp1, "imputed_scores.csv", row.names = FALSE)

# IPW analysis, weighted training
set.seed(123)
final_fit_1_ipw <- cv.glmnet(X_trainValid_1, y_trainValid_all, family = "binomial", alpha = 0.5, type.measure = "auc", nfolds = 10, 
                             weights = trainValid$w_trim, standardize = TRUE)
final_fit_2_ipw <- cv.glmnet(X_trainValid_2, y_trainValid_all, family = "binomial", alpha = 0.5, type.measure = "auc", nfolds = 10, 
                             weights = trainValid$w_trim, standardize = TRUE)
final_fit_3_ipw <- cv.glmnet(X_trainValid_3, y_trainValid_all, family = "binomial", alpha = 0.5, type.measure = "auc", nfolds = 10, 
                             weights = trainValid$w_trim, standardize = TRUE)
final_fit_4_ipw <- cv.glmnet(X_trainValid_4, y_trainValid_all, family = "binomial", alpha = 0.5, type.measure = "auc", nfolds = 10, 
                             weights = trainValid$w_trim, standardize = TRUE)
final_fit_5_ipw <- cv.glmnet(X_trainValid_5, y_trainValid_all, family = "binomial", alpha = 0.5, type.measure = "auc", nfolds = 10, 
                             weights = trainValid$w_trim, standardize = TRUE)
final_fit_6_ipw <- cv.glmnet(X_trainValid_6, y_trainValid_all, family = "binomial", alpha = 0.5, type.measure = "auc", nfolds = 10, 
                         weights = trainValid$w_trim, standardize = TRUE)

p_test_1_weighted <- as.numeric(predict(final_fit_1_ipw, newx = X_test_1, s = "lambda.min", type = "response"))
p_test_2_weighted <- as.numeric(predict(final_fit_2_ipw, newx = X_test_2, s = "lambda.min", type = "response"))
p_test_3_weighted <- as.numeric(predict(final_fit_3_ipw, newx = X_test_3, s = "lambda.min", type = "response"))
p_test_4_weighted <- as.numeric(predict(final_fit_4_ipw, newx = X_test_4, s = "lambda.min", type = "response"))
p_test_5_weighted <- as.numeric(predict(final_fit_5_ipw, newx = X_test_5, s = "lambda.min", type = "response"))
p_test_6_weighted <- as.numeric(predict(final_fit_6_ipw, newx = X_test_6, s = "lambda.min", type = "response"))

weights_test <- as.numeric(test$w_trim)

# Calculate weighted AUCs
boot_auc_weightedROC <- function(pred, y_test, w, nboot = 1000, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  n <- length(y_test)
  aucs <- numeric(nboot)
  
  for (b in seq_len(nboot)) {
    idx <- sample.int(n, n, replace = TRUE)
    tp_fp <- WeightedROC::WeightedROC(pred[idx], y_test[idx], w[idx])
    aucs[b] <- WeightedROC::WeightedAUC(tp_fp)
  }
  aucs
}

# Unweighted training, weighted AUCs on test
preds <- list(p_test_1, p_test_2, p_test_3, p_test_4, p_test_5, p_test_6)

results_ipw <- lapply(seq_along(preds), function(i) {
  aucs <- boot_auc_weightedROC(pred = preds[[i]], y_test = y_test_all, w = weights_test, nboot = 1000, seed = 123+i)
  tp.fp <- WeightedROC(preds[[i]], y_test_all, weights_test)
  
  tibble(
    model   = i,    
    auc_hat = WeightedAUC(tp.fp),
    ci_low  = quantile(aucs, 0.025),
    ci_high = quantile(aucs, 0.975)
  )
})

df_results_ipw <- bind_rows(results_ipw)
write.csv(df_results_ipw, "ipw_weightedTest.csv", row.names = FALSE)

# Weighted training, weighted AUCs on test
preds_weighted <- list(p_test_1_weighted, p_test_2_weighted, p_test_3_weighted, p_test_4_weighted, p_test_5_weighted, p_test_6_weighted)

results_ipw_weightedTrain <- lapply(seq_along(preds_weighted), function(i) {
  aucs <- boot_auc_weightedROC(pred = preds_weighted[[i]], y_test = y_test_all, w = weights_test, nboot = 1000, seed = 123+i)
  tp.fp <- WeightedROC(preds_weighted[[i]], y_test_all, weights_test)
  
  tibble(
    model   = i,    
    auc_hat = WeightedAUC(tp.fp),
    ci_low  = quantile(aucs, 0.025),
    ci_high = quantile(aucs, 0.975)
  )
})

df_results_ipw_weightedTrain <- bind_rows(results_ipw_weightedTrain)
write.csv(df_results_ipw_weightedTrain, "ipw_weightedTrainingTest.csv", row.names = FALSE)

# Visualization
# Dataframes with AUCs: df_results_ipw_weightedTrain (weighted training, weighted test), df_results_ipw (normal training, weighted test),
# df_results (normal traning, normal test)
df_results_from1 <- df_results[-1, ]

# Combine dataframes
df_plot_ipw <- bind_rows(
  df_results_ipw_weightedTrain %>% mutate(analysis = "Weighted training and test"),
  df_results_ipw %>% mutate(analysis = "Weighted test"),
  df_results_from1 %>% mutate(analysis = "Unweighted")
)

df_plot_ipw$analysis <- factor(
  df_plot_ipw$analysis,
  levels = c("Unweighted", "Weighted test", "Weighted training and test")
)

cbPalette <- c("#999999", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7")

ggplot(df_plot_ipw, aes(x = factor(model), y = auc_hat, color = analysis, shape=analysis)) +
  geom_point(position = position_dodge(width = 0.4), size = 2.5) +
  geom_errorbar(aes(ymin = ci_low, ymax = ci_high),
    position = position_dodge(width = 0.4), width = 0.15, linewidth = 0.6) +
  labs(x = "Model", y = "AUC (95% CI)", color = "Analysis", shape = "Analysis") +
  scale_y_continuous(limits = c(0.55, 0.80)) +
  theme_minimal(base_size = 12) +
  scale_colour_manual(values=cbPalette) +
  theme(legend.position = "top", panel.grid.minor = element_blank())


# Weighted ORs
# Replacing cell counts with weighted sums

or_8020_weighted <- function(y, p, w, corr = 0.5) {
  y <- as.integer(y)
  w <- as.numeric(w)
  
  q20 <- as.numeric(stats::quantile(p, 0.20, na.rm = TRUE))
  q80 <- as.numeric(stats::quantile(p, 0.80, na.rm = TRUE))
  
  high <- p >= q80
  low  <- p <= q20
  mid  <- !low & !high
  
  or_from_groups_w <- function(exposed, reference) {
    a <- sum(w[exposed]    * (y[exposed]    == 1), na.rm = TRUE)
    b <- sum(w[exposed]    * (y[exposed]    == 0), na.rm = TRUE)
    c <- sum(w[reference]  * (y[reference]  == 1), na.rm = TRUE)
    d <- sum(w[reference]  * (y[reference]  == 0), na.rm = TRUE)
    
    # continuity correction (applied to weighted cell totals)
    if (any(c(a, b, c, d) == 0)) { a <- a + corr; b <- b + corr; c <- c + corr; d <- d + corr }
    (a * d) / (b * c)
  }
  
  c(
    high_vs_low  = or_from_groups_w(high, low),
    mid_vs_low   = or_from_groups_w(mid,  low),
    high_vs_rest = or_from_groups_w(high, !high)
  )
}

boot_or_vec_weighted <- function(y, p, w, nboot = 1000, corr = 0.5, seed=NULL) {
  set.seed(seed)
  n <- length(y); stopifnot(length(p) == n)
  ors_mat <- matrix(NA_real_, nrow = nboot, ncol = 3)
  colnames(ors_mat) <- c("high_vs_low","mid_vs_low","high_vs_rest")
  
  for (i in seq_len(nboot)) {
    idx <- sample.int(n, n, replace = TRUE)
    ors_mat[i, ] <- or_8020_weighted(y[idx], p[idx], w=w[idx], corr = corr)  
  }
  or_hat <- or_8020_weighted(y, p, w, corr = corr)[colnames(ors_mat)] # point estimate of the original data
  
  contrasts <- colnames(ors_mat)
  tibble(
    contrast = contrasts,
    OR       = as.numeric(or_hat),
    CI_low   = apply(ors_mat, 2, stats::quantile, probs = 0.025, na.rm = TRUE),
    CI_high  = apply(ors_mat, 2, stats::quantile, probs = 0.975, na.rm = TRUE)
  )
}

results_or_weighted <- lapply(seq_along(preds), function(i) {
  ors <- boot_or_vec_weighted(y_test_all, preds[[i]], w=weights, nboot = 1000, seed = 123+i)
  ors$model <- i
  ors <- ors[, c("model", "contrast", "OR", "CI_low", "CI_high")]
  ors
})

df_results_or_weighted <- bind_rows(results_or_weighted)
write.csv(df_results_or_weighted, "ipw_weightedOR_pointAndBootstrap.csv", row.names = FALSE)


results_or_weightedTraining <- lapply(seq_along(preds_weighted), function(i) {
  ors <- boot_or_vec_weighted(y_test_all, preds_weighted[[i]], w=weights, nboot = 1000, seed = 123+i)
  ors$model <- i
  ors <- ors[, c("model", "contrast", "OR", "CI_low", "CI_high")]
  ors
})

df_results_or_weightedTraining <- bind_rows(results_or_weightedTraining)
write.csv(df_results_or_weightedTraining, "ipw_weightedOR_weightedTraining_pointAndBootstrap.csv", row.names = FALSE)

# Imputed mean scores - estimate performance on a test set expanded with imputed data
test_mice <- read.csv('test_addMice.csv')

# Pre-residualize PRS consistent with the main analysis
test_mice$ANX_PRS_res = test_mice$ANX_PRS - predict(lm.anx.train, newdata=test_mice)
test_mice$MDD_PRS_res = test_mice$MDD_PRS - predict(lm.mdd.train, newdata=test_mice)
test_mice$PTSD_PRS_res = test_mice$PTSD_PRS - predict(lm.ptsd.train, newdata=test_mice)

y_test_all_mice <- as.numeric(test_mice$F_mood)
stopifnot(all(y_test_all_mice %in% c(0L, 1L)))

X_test_1_mice <- as.matrix(test_mice[, c(predictor_vars_0, predictor_vars_1)])
X_test_2_mice <- as.matrix(test_mice[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2)])
X_test_3_mice <- as.matrix(test_mice[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3)])
X_test_4_mice <- as.matrix(test_mice[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, predictor_vars_4)])
X_test_5_mice <- as.matrix(test_mice[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, predictor_vars_4, predictor_vars_5)])
X_test_6_mice <- as.matrix(test_mice[, c(predictor_vars_0, predictor_vars_1, predictor_vars_2, predictor_vars_3, predictor_vars_4, predictor_vars_5, predictor_vars_6)])

# Calculate AUC on the hold-out test set
p_test_1_mice <- as.numeric(predict(final_fit_1, newx = X_test_1_mice, s = "lambda.min", type = "response"))
p_test_2_mice <- as.numeric(predict(final_fit_2, newx = X_test_2_mice, s = "lambda.min", type = "response"))
p_test_3_mice <- as.numeric(predict(final_fit_3, newx = X_test_3_mice, s = "lambda.min", type = "response"))
p_test_4_mice <- as.numeric(predict(final_fit_4, newx = X_test_4_mice, s = "lambda.min", type = "response"))
p_test_5_mice <- as.numeric(predict(final_fit_5, newx = X_test_5_mice, s = "lambda.min", type = "response"))
p_test_6_mice <- as.numeric(predict(final_fit_6, newx = X_test_6_mice, s = "lambda.min", type = "response"))

preds_mice <- list(p_test_1_mice, p_test_2_mice, p_test_3_mice, p_test_4_mice, p_test_5_mice, p_test_6_mice)

results_mice <- lapply(seq_along(preds_mice), function(i) {
  aucs <- boot_auc(preds_mice[[i]], y_test_all_mice, nboot = 1000, seed=123+i)
  roc_test <- pROC::roc(response = y_test_all_mice, predictor = preds_mice[[i]], levels = c(0, 1), direction = "<")
  auc_hat <- as.numeric(pROC::auc(roc_test))
  
  tibble(
    model   = i,                         
    auc_hat = auc_hat,
    ci_low  = quantile(aucs, 0.025),
    ci_high = quantile(aucs, 0.975)
  )
})

df_results_mice <- bind_rows(results_mice)
write.csv(df_results_mice, "aucs_mice.csv")

# Calculate ORs on the expanded test set
results_or_mice <- lapply(seq_along(preds_mice), function(i) {
  ors <- boot_or_vec(y_test_all_mice, preds_mice[[i]], nboot = 1000, seed = 123+i)
  ors$model <- i
  ors <- ors[, c("model", "contrast", "OR", "CI_low", "CI_high")]
  ors
})

df_results_or_mice <- bind_rows(results_or_mice)
write.csv(df_results_or_mice, 'or_bootstrap_models_test_mice_04feb26.csv')

# ICD10-only outcomes
y_trainValid_all_npr <- as.numeric(trainValid$F_mood_npr) 
y_test_all_npr <- as.numeric(test$F_mood_npr)

stopifnot(all(y_trainValid_all_npr %in% c(0L, 1L)))
stopifnot(all(y_test_all_npr %in% c(0L, 1L)))

set.seed(123)
final_fit_1_npr <- cv.glmnet(X_trainValid_1, y_trainValid_all_npr, family = "binomial", alpha = 0.5, type.measure = "auc",
                         nfolds = 10, weights = NULL, standardize = TRUE)
final_fit_2_npr <- cv.glmnet(X_trainValid_2, y_trainValid_all_npr, family = "binomial", alpha = 0.5, type.measure = "auc",
                             nfolds = 10, weights = NULL, standardize = TRUE)
final_fit_3_npr <- cv.glmnet(X_trainValid_3, y_trainValid_all_npr, family = "binomial", alpha = 0.5, type.measure = "auc",
                             nfolds = 10, weights = NULL, standardize = TRUE)
final_fit_4_npr <- cv.glmnet(X_trainValid_4, y_trainValid_all_npr, family = "binomial", alpha = 0.5, type.measure = "auc",
                             nfolds = 10, weights = NULL, standardize = TRUE)
final_fit_5_npr <- cv.glmnet(X_trainValid_5, y_trainValid_all_npr, family = "binomial", alpha = 0.5, type.measure = "auc",
                             nfolds = 10, weights = NULL, standardize = TRUE)
final_fit_6_npr <- cv.glmnet(X_trainValid_6, y_trainValid_all_npr, family = "binomial", alpha = 0.5, type.measure = "auc",
                             nfolds = 10, weights = NULL, standardize = TRUE)

p_test_1_npr <- as.numeric(predict(final_fit_1_npr, newx = X_test_1, s = "lambda.min", type = "response"))
p_test_2_npr <- as.numeric(predict(final_fit_2_npr, newx = X_test_2, s = "lambda.min", type = "response"))
p_test_3_npr <- as.numeric(predict(final_fit_3_npr, newx = X_test_3, s = "lambda.min", type = "response"))
p_test_4_npr <- as.numeric(predict(final_fit_4_npr, newx = X_test_4, s = "lambda.min", type = "response"))
p_test_5_npr <- as.numeric(predict(final_fit_5_npr, newx = X_test_5, s = "lambda.min", type = "response"))
p_test_6_npr <- as.numeric(predict(final_fit_6_npr, newx = X_test_6, s = "lambda.min", type = "response"))

preds_npr <- list(p_test_1_npr, p_test_2_npr, p_test_3_npr, p_test_4_npr, p_test_5_npr, p_test_6_npr)

results_npr <- lapply(seq_along(preds_npr), function(i) {
  aucs <- boot_auc(preds_npr[[i]], y_test_all_npr, nboot = 1000, seed=123+i)
  roc_test <- pROC::roc(response = y_test_all_npr, predictor = preds_npr[[i]], levels = c(0, 1), direction = "<")
  auc_hat <- as.numeric(pROC::auc(roc_test))
  
  tibble(
    model   = i,                         
    auc_hat = auc_hat,
    ci_low  = quantile(aucs, 0.025),
    ci_high = quantile(aucs, 0.975)
  )
})

df_results_npr <- bind_rows(results_npr)
write.csv(df_results_npr, "aucs_npr.csv")

# Calculate ORs on test set for ICD10-only outcomes
results_or_npr <- lapply(seq_along(preds_npr), function(i) {
  ors <- boot_or_vec(y_test_all_npr, preds_npr[[i]], nboot = 1000, seed = 123+i)
  ors$model <- i
  ors <- ors[, c("model", "contrast", "OR", "CI_low", "CI_high")]
  ors
})

df_results_or_npr <- bind_rows(results_or_npr)
write.csv(df_results_or_npr, 'or_bootstrap_models_test_npr.csv')

# Plot AUCs from mice and NPR analyses together

# Dataframes with AUCs: df_results_mice (test set expanded with imputed data), df_results_npr (only NPR-derived outcomes),
# df_results (normal traning, normal test)
df_results_from1 <- df_results[-1, ]

# Combine dataframes
df_plot_miceNpr <- bind_rows(
  df_results_mice %>% mutate(analysis = "Imputed data"),
  df_results_npr %>% mutate(analysis = "ICD10 outcomes"),
  df_results_from1 %>% mutate(analysis = "Main analysis")
)

df_plot_miceNpr$analysis <- factor(
  df_plot_miceNpr$analysis,
  levels = c("Main analysis", "Imputed data", "ICD10 outcomes")
)

# main and imputed
ggplot(subset(df_plot_miceNpr, analysis=="Main analysis" | analysis=="Imputed data"), aes(x = factor(model), y = auc_hat, color = analysis, shape = analysis)) +
  geom_point(position = position_dodge(width = 0.4), size = 2.5) +
  geom_errorbar(aes(ymin = ci_low, ymax = ci_high),
                position = position_dodge(width = 0.4), width = 0.15, linewidth = 0.6) +
  labs(x = "Model", y = "AUC (95% CI)", color = "Analysis", shape = "Analysis") +
  scale_y_continuous(limits = c(0.55, 0.80)) +
  theme_minimal(base_size = 12) +
  scale_colour_manual(values=cbPalette) +
  theme(legend.position = "top", panel.grid.minor = element_blank())

# main and NPR outcomes
ggplot(subset(df_plot_miceNpr, analysis=="Main analysis" | analysis=="ICD10 outcomes"), aes(x = factor(model), y = auc_hat, color = analysis, shape = analysis)) +
  geom_point(position = position_dodge(width = 0.4), size = 2.5) +
  geom_errorbar(aes(ymin = ci_low, ymax = ci_high),
                position = position_dodge(width = 0.4), width = 0.15, linewidth = 0.6) +
  labs(x = "Model", y = "AUC (95% CI)", color = "Analysis", shape = "Analysis") +
  scale_y_continuous(limits = c(0.55, 0.80)) +
  theme_minimal(base_size = 12) +
  scale_colour_manual(values=cbPalette) +
  theme(legend.position = "top", panel.grid.minor = element_blank())


# Survival analysis
# Observation period: 1-5 years after questionnaire completion
trainValid_cox <- read.csv('traiing_cox.csv')
test_cox <- read.csv('test_cox.csv')

# Pre-residualize PRS as in the main analysis
test_cox$ANX_PRS_res = test_cox$ANX_PRS - predict(lm.anx.train, newdata=test_cox)
test_cox$MDD_PRS_res = test_cox$MDD_PRS - predict(lm.mdd.train, newdata=test_cox)
test_cox$PTSD_PRS_res = test_cox$PTSD_PRS - predict(lm.ptsd.train, newdata=test_cox)

y_train_cox <- Surv(time=trainValid_cox$time, event=trainValid_cox$status)

set.seed(123)
final_fit_1_cox <- cv.glmnet(X_trainValid_1, y_train_cox, family = "cox", alpha = 0.5, nfolds = 10, weights = NULL, standardize = TRUE)
final_fit_2_cox <- cv.glmnet(X_trainValid_2, y_train_cox, family = "cox", alpha = 0.5, nfolds = 10, weights = NULL, standardize = TRUE)
final_fit_3_cox <- cv.glmnet(X_trainValid_3, y_train_cox, family = "cox", alpha = 0.5, nfolds = 10, weights = NULL, standardize = TRUE)
final_fit_4_cox <- cv.glmnet(X_trainValid_4, y_train_cox, family = "cox", alpha = 0.5, nfolds = 10, weights = NULL, standardize = TRUE)
final_fit_5_cox <- cv.glmnet(X_trainValid_5, y_train_cox, family = "cox", alpha = 0.5, nfolds = 10, weights = NULL, standardize = TRUE)
final_fit_6_cox <- cv.glmnet(X_trainValid_6, y_train_cox, family = "cox", alpha = 0.5, nfolds = 10, weights = NULL, standardize = TRUE)

pred_1_cox <- as.numeric(predict(final_fit_1_cox, newx = X_test_1, s = "lambda.min", type = "link"))
pred_2_cox <- as.numeric(predict(final_fit_2_cox, newx = X_test_2, s = "lambda.min", type = "link"))
pred_3_cox <- as.numeric(predict(final_fit_3_cox, newx = X_test_3, s = "lambda.min", type = "link"))
pred_4_cox <- as.numeric(predict(final_fit_4_cox, newx = X_test_4, s = "lambda.min", type = "link"))
pred_5_cox <- as.numeric(predict(final_fit_5_cox, newx = X_test_5, s = "lambda.min", type = "link"))
pred_6_cox <- as.numeric(predict(final_fit_6_cox, newx = X_test_6, s = "lambda.min", type = "link"))

# C-index
preds_cox <- list(pred_1_cox, pred_2_cox, pred_3_cox, pred_4_cox, pred_5_cox, pred_6_cox)

boot_cox <-function(pred, time, status, nboot = 1000, seed=1) {
  set.seed(seed)
  n <- length(time)
  cvals <- numeric(nboot)
  
  for (i in seq_len(nboot)) {
    idx <- sample(seq_len(n), n, replace=TRUE)
    
    c1 <- concordance(Surv(time[idx], status[idx]) ~ pred[idx])$concordance
    c2 <- concordance(Surv(time[idx], status[idx]) ~ I(-pred[idx]))$concordance
    
    cvals[i] <- max(c1, c2)
  }
  return(cvals)
}

results_cox <- lapply(seq_along(preds_cox), function(i) {
  c1 <- concordance(Surv(time=test_cox$time, event=test_cox$status) ~ preds_cox[[i]])$concordance
  c2 <- concordance(Surv(time=test_cox$time, event=test_cox$status) ~ I(-preds_cox[[i]]))$concordance
  
  tibble(
    model = i,                        
    c_index  = max(c1,c2),
    flipped = (c2>c1)
  )
})

df_results_cox <- bind_rows(results_cox)
write.csv(df_results_cox, 'cox_cvals_pointEstimates.csv')


results_cox_boot <- lapply(seq_along(preds_cox), function(i) {
  cvals <- boot_cox(pred = preds_cox[[i]], time = test_cox$time, status = test_cox$status, nboot = 1000, seed=123+i)
  
  tibble(
    model   = i,                        
    c_index     = mean(cvals),
    ci_low  = quantile(cvals, 0.025),
    ci_high = quantile(cvals, 0.975)
  )
})
df_results_cox_boot <- bind_rows(results_cox_boot)
write.csv(df_results_cox_boot, 'cox_cvals_bootstrapOnly.csv')


# Function for HRs
hr_cox <- function(time=test_cox$time, event=test_cox$status, level='low', risk) {
  q20 <- quantile(risk, 0.20)
  q80 <- quantile(risk, 0.80)
  
  group <- cut(
    risk,
    breaks = c(-Inf, q20, q80, Inf),
    labels = c("low", "mid", "high")
  )
  cox_grp <- coxph(Surv(time, event) ~ relevel(group, ref=level))
  s <- summary(cox_grp)
  
  hr  <- s$conf.int["relevel(group, ref = level)high", "exp(coef)"]
  lo  <- s$conf.int["relevel(group, ref = level)high", "lower .95"]
  hi  <- s$conf.int["relevel(group, ref = level)high", "upper .95"]

  out <- data.frame(
    HR_high_vs_ref = hr,
    CI_low = lo,
    CI_high = hi
  )
  
  return(out)
}

results_hr_cox <- lapply(seq_along(preds_cox), function(i) {
  hr_res <- hr_cox(risk=preds_cox[[i]])
})

results_hr_cox_df <- bind_rows(results_hr_cox, .id = "model")
write.csv(results_hr_cox_df, 'cox_hr.csv')



