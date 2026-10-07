# Random-intercept logistic model for clinic, one fit per imputed dataset.
# Called by hierarchical_clinic_live_birth.py.
#
# Input <name>.csv: y (0/1), clinic (label), x1..xk (dummy-coded, scaled, no constant).
# Output alongside it:
#   <name>_fixef.csv   term, estimate (intercept first)
#   <name>_vcov.csv    fixed-effect covariance, same order
#   <name>_meta.csv    clinic variance, n, n_clinics, singular, warnings
#
# y ~ x1 + ... + xk + (1 | clinic), binomial logit, Laplace, bobyqa.
#
# Usage: Rscript fit_glmer_clinic.R imp1.csv imp2.csv ...

suppressPackageStartupMessages(library(lme4))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 0) stop("no input files given")

for (path in args) {
  d <- read.csv(path, check.names = FALSE)
  d$clinic <- factor(d$clinic)
  xs <- setdiff(names(d), c("y", "clinic"))
  f <- as.formula(paste("y ~", paste(xs, collapse = " + "), "+ (1 | clinic)"))

  msgs <- character(0)
  fit <- withCallingHandlers(
    glmer(f, data = d, family = binomial(link = "logit"),
          control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))),
    warning = function(w) {
      msgs <<- c(msgs, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  # lme4 also records convergence problems on the fit itself
  msgs <- c(msgs, fit@optinfo$conv$lme4$messages)
  singular <- isSingular(fit)

  stem <- sub("\\.csv$", "", path)
  fe <- fixef(fit)
  write.csv(data.frame(term = names(fe), estimate = unname(fe)),
            paste0(stem, "_fixef.csv"), row.names = FALSE)
  write.csv(as.matrix(vcov(fit)), paste0(stem, "_vcov.csv"))
  vc <- as.data.frame(VarCorr(fit))
  write.csv(data.frame(
    clinic_variance = vc$vcov[vc$grp == "clinic"],
    n = nobs(fit),
    n_clinics = nlevels(d$clinic),
    singular = singular,
    messages = paste(unique(msgs), collapse = " | ")
  ), paste0(stem, "_meta.csv"), row.names = FALSE)

  cat(sprintf("%s: n=%d clinics=%d var=%.4f singular=%s%s\n",
              basename(path), nobs(fit), nlevels(d$clinic),
              vc$vcov[vc$grp == "clinic"], singular,
              if (length(msgs)) paste0(" WARN: ", paste(unique(msgs), collapse = " | ")) else ""))
}
