pacman::p_load(tidyverse, fpp3, xgboost, pROC, ranger, fredr, glmnet, knitr)
fm <- read_csv("data/fredmd_transformed.csv")

dir.create("results", showWarnings = FALSE)


fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   
y <- fm_u$y_next                                     

train <- fm_u$date < as.Date("1979-12-01")                                    
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") 

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]


mean(y_train)
mean(y_val)

# Implied cumulative change in the unemployment rate over each sample
c(train_total = sum(y_train), val_total = sum(y_val))

#Choosing lambda on the validation sample
grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

# Validation RMSE at the chosen lambdas and at the two ends of the grid
validation |>
  group_by(method) |>
  summarise(rmse_min = min(rmse),
            rmse_largest_lambda = rmse[lambda == max(lambda)],
            rmse_smallest_lambda = rmse[lambda == min(lambda)])
sd(y_val)   # RMSE of forecasting the validation-sample mean, for reference

saveRDS(list(validation = validation, lam_lasso = lam_lasso, lam_ridge = lam_ridge),
        "results/part2_validation.rds")


first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)
"UNRATE" %in% kept$series

saveRDS(kept, "results/part2_kept.rds")

# Horse race
origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results

part2_race <- tibble(date = fm_u$date[origins],
                     target = fm_u$date[origins] %m+% months(1),
                     e_ar, e_ridge, e_lasso, n_kept)
saveRDS(part2_race, "results/part2_race.rds")

length(origins)
unrate_results |>
  mutate(pct_change_vs_AR = 100 * (RMSE / RMSE[Model == "AR(1)"] - 1))

# Diebold-Mariano test: AR(1) vs lasso
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)


tibble(date = fm_u$date[origins], n_kept) |>
  ggplot(aes(date, n_kept)) +
  geom_line() +
  labs(title = "Number of Series Kept by the Lasso in Each Training Sample",
       x = "Forecast origin", y = "Series with non-zero parameter") +
  theme_minimal()
summary(n_kept)


kept_at <- function(T) {
  cf <- coef(glmnet(X[1:(T - 1), ], y[1:(T - 1)], alpha = 1, lambda = grid), s = lam_lasso)
  setdiff(rownames(cf)[cf[, 1] != 0], "(Intercept)")
}
kept_first <- kept_at(origins[1])
kept_last  <- kept_at(origins[length(origins)])
kept_stability <- list(first = kept_first, last = kept_last,
                       both = intersect(kept_first, kept_last))
kept_stability
saveRDS(kept_stability, "results/part2_kept_stability.rds")

#Sparse vs. dense
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

race_unrate <- penalized_race("UNRATE")
race_houst  <- penalized_race("HOUST")
race_unrate
race_houst
saveRDS(bind_rows(race_unrate, race_houst), "results/part2_sparse_dense.rds")


d_h <- fm |> mutate(y_next = lead(HOUST)) |> filter(!is.na(y_next))
X_h <- d_h |> select(-date, -y_next) |> as.matrix()
y_h <- d_h$y_next
tr_h  <- d_h$date < as.Date("1979-12-01")
va_h  <- d_h$date >= as.Date("1979-12-01") & d_h$date < as.Date("1989-12-01")
fst_h <- d_h$date < as.Date("1989-12-01")
lam_h <- c(ridge = 0, lasso = 1) |>
  map_dbl(function(a) {
    f <- glmnet(X_h[tr_h, ], y_h[tr_h], alpha = a, lambda = grid)
    grid[which.min(colMeans((y_h[va_h] - predict(f, X_h[va_h, ]))^2))]
  })
houst_coefs <- tibble(
  model = c("AR(1) (OLS)", "Ridge", "Lasso"),
  lambda = c(NA, lam_h["ridge"], lam_h["lasso"]),
  beta_HOUST = c(
    coef(lm(y_h[fst_h] ~ X_h[fst_h, "HOUST"]))[2],
    coef(glmnet(X_h[fst_h, ], y_h[fst_h], alpha = 0, lambda = grid), s = lam_h["ridge"])["HOUST", 1],
    coef(glmnet(X_h[fst_h, ], y_h[fst_h], alpha = 1, lambda = grid), s = lam_h["lasso"])["HOUST", 1]))
houst_coefs
saveRDS(houst_coefs, "results/part2_houst_coefs.rds")

# Which series does the lasso use to forecast housing starts?
b_h <- coef(glmnet(X_h[fst_h, ], y_h[fst_h], alpha = 1, lambda = grid), s = lam_h["lasso"])
houst_lasso_kept <- tibble(series = rownames(b_h), beta = b_h[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))
houst_lasso_kept
saveRDS(houst_lasso_kept, "results/part2_houst_lasso_kept.rds")



elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

# Peak vs. temperature
ggplot(elec, aes(Temp, Peak)) +
  geom_point(alpha = 0.4) +
  geom_smooth(se = FALSE, color = "#D55E00") +
  labs(title = "Daily Peak Electricity Demand vs. Maximum Temperature, Victoria 2012-2014",
       x = "Daily maximum temperature (degrees C)", y = "Peak half-hourly demand (GW)") +
  theme_minimal()

# Temperature at which peak demand is lowest
q <- coef(lm(Peak ~ Temp + I(Temp^2), data = elec))
-q[2] / (2 * q[3])

#Tune boosting on a validation sample
features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]
nrow(xgb_grid)
best

# Average validation RMSE by tree depth
xgb_grid |> group_by(depth) |> summarise(mean_rmse = mean(val_rmse), best_rmse = min(val_rmse))

saveRDS(xgb_grid, "results/part3_xgb_grid.rds")

#horse race
test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)
saveRDS(elec_fc, "results/part3_elec_fc.rds")

# Days in 2014 above the 2012-2013 maximum
max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))

# Same days, with temperature and forecast errors
elec_fc |>
  filter(Actual > max(elec$Peak[year(elec$Date) <= 2013])) |>
  left_join(select(elec, Date, Temp), by = "Date") |>
  transmute(Date, Temp, Actual,
            err_quadratic = Actual - quadratic,
            err_forest = Actual - forest,
            err_boosting = Actual - boosting)

#Feature engineering: yesterday's temperature
features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)
saveRDS(elec_fc2, "results/part3_elec_fc2.rds")

# Before vs. after adding TempLag1, all models together
elec_fc |>
  left_join(select(elec_fc2, -Actual), by = "Date") |>
  elec_accuracy()


if (nzchar(Sys.getenv("FRED_API_KEY"))) {
  ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
  rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                   select(date, value) |>
                   rename(!!id := value)) |>
    reduce(inner_join, by = "date")
  write_csv(rec_raw, "data/recession_data.csv")
}

rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)

#Horse Race
rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,                    # term spread
           dunemp = UNRATE - lag(UNRATE, 3),       # 3-month change in unemployment
           rec_h = lead(USREC, h)) |>              # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                        # outcomes known by month o
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")

# Bier Score
score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)

rec_raw |>
  filter(date >= as.Date("1954-01-01"), date <= as.Date("2024-12-01")) |>
  summarise(months = n(),
            recession_months = sum(USREC),
            recessions = sum(USREC == 1 & lag(USREC, default = 0) == 0))
# Recessions inside the test period (targets 1980-2024)
rec_raw |>
  filter(date >= as.Date("1980-01-01"), date <= as.Date("2024-12-01")) |>
  summarise(recessions = sum(USREC == 1 & lag(USREC, default = 0) == 0))

# Logit forecast
rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()

# Forecast in the first month of each recession and 3 months before it starts
rec_starts <- rec_fc_3 |>
  filter(y == 1, lag(y, default = 0) == 0) |>
  pull(target)
rec_fc_3 |>
  filter(target %in% c(rec_starts, rec_starts %m-% months(3), rec_starts %m+% months(3))) |>
  select(target, y, logit_unemp)

# ROC curve and calibration
roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))

rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))

# How TPR and FPR change with the threshold
tibble(threshold = c(0.10, 0.15, 0.20, 0.25, 0.30, 0.40)) |>
  mutate(TPR = map_dbl(threshold, \(c) mean(rec_fc_3$logit_unemp[rec_fc_3$y == 1] > c)),
         FPR = map_dbl(threshold, \(c) mean(rec_fc_3$logit_unemp[rec_fc_3$y == 0] > c)))


