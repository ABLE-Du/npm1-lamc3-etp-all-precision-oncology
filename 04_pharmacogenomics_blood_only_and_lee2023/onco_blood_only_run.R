# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

# Plan-A Blood-Only (Hematopoietic and Lymphoid) oncoPredict 1.3.1 Runner (v2, Fast Batch Matrix Mode).
# Writes strictly inside continuation_v2/blood_only_track/.
# Preserves all frozen numerical settings from frozen_protocol.json and onco_common.R:
#   - Grouped 5-fold x 3-repeat CV (seeds 20261124/25/26) on blood-only cell lines
#   - Fold-local eb, train-only bottom-20% variance filter, powerTransformPhenotype=FALSE
#   - Uses mathematically equivalent private Resp ~ X ridge matrix predictor (verified to <=1e-10 vs wide formula)
#   - Minimum 50 independent blood biological groups for blood-only CV
#   - Never alters any frozen v1 files or deliverables

options(stringsAsFactors = FALSE, warn = 1)
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: onco_blood_only_run_v2.R <domain|prepare_cache|verify_equiv|cv_predict|cv_predict_batch|stability|stability_batch> [args...]")
}

mode <- args[1]
valid_modes <- c("domain", "prepare_cache", "verify_equiv", "cv_predict", "cv_predict_batch", "stability", "stability_batch")
stopifnot(mode %in% valid_modes)

ROOT <- Sys.getenv("SCH_ETP_01_PHASE6_ROOT", "./workspace/phase6_drug_prioritization_v1")
CONT <- file.path(ROOT, "continuation_v2")
source(file.path(ROOT, "scripts/onco_common.R"))
require_onco()

make_fast_matrix_predictor <- function() {
  require_onco()
  calc_original <- oncoPredict::calcPhenotype
  ridge_original <- ridge::linearRidge
  predict_original <- getFromNamespace("predict.ridgeLinear", "ridge")
  eig_svd_fallback <- function(x) {
    stopifnot(nrow(x) <= ncol(x))
    eg <- eigen(tcrossprod(x), symmetric = TRUE)
    d <- sqrt(pmax(eg$values, 0))
    tol <- 1e-12 * max(d)
    keep <- d > tol
    v <- matrix(0, ncol(x), length(d))
    if (any(keep)) {
      v[, keep] <- sweep(crossprod(x, eg$vectors[, keep, drop = FALSE]), 2, d[keep], "/")
    }
    list(d = ifelse(keep, d, 1e-15), u = eg$vectors, v = v)
  }
  eig_env <- new.env(parent = environment(ridge_original))
  eig_env$svd <- function(x, nu = min(dim(x)), nv = min(dim(x)), LINPACK = FALSE) eig_svd_fallback(x)
  ridge_eig <- ridge_original
  environment(ridge_eig) <- eig_env

  env <- new.env(parent = environment(calc_original))
  env$linearRidge <- function(formula, data, ...) {
    stopifnot(
      identical(as.character(formula), c("~", "Resp", ".")),
      is.data.frame(data),
      "Resp" %in% names(data),
      !anyDuplicated(names(data))
    )
    ids <- setdiff(names(data), "Resp")
    stopifnot(length(ids) > 100, all(vapply(data, is.numeric, logical(1))))
    X <- as.matrix(data[, ids, drop = FALSE])
    stopifnot(all(is.finite(X)), all(is.finite(data$Resp)))
    md <- data.frame(Resp = data$Resp, row.names = rownames(data))
    md$X <- I(X)
    fit <- tryCatch(
      ridge_original(Resp ~ X, data = md, ...),
      error = function(e) {
        if (grepl("dgesdd", conditionMessage(e), fixed = TRUE) && nrow(X) <= ncol(X)) {
          cat(utc(), "DGESDD_EIGEN_FALLBACK_USED n=", nrow(X), "p=", ncol(X), "\n")
          ridge_eig(Resp ~ X, data = md, ...)
        } else {
          stop(e)
        }
      }
    )
    attr(fit, "SCH_ETP_01_matrix_predictors") <- ids
    fit
  }
  env$predict <- function(object, newdata, ...) {
    ids <- attr(object, "SCH_ETP_01_matrix_predictors")
    if (inherits(object, "ridgeLinear") && !is.null(ids)) {
      stopifnot(all(ids %in% names(newdata)), length(ids) == ncol(newdata))
      X <- as.matrix(newdata[, ids, drop = FALSE])
      md <- data.frame(row.names = rownames(newdata))
      md$X <- I(X)
      predict_original(object, newdata = md, ...)
    } else {
      stats::predict(object, newdata = newdata, ...)
    }
  }
  matrix_calc <- calc_original
  environment(matrix_calc) <- env
  pe <- new.env(parent = environment(onco_predict))
  pe$matrix_calc <- matrix_calc
  src <- paste(deparse(onco_predict, width.cutoff = 500), collapse = "\n")
  hit <- gregexpr("oncoPredict::calcPhenotype", src, fixed = TRUE)[[1]]
  stopifnot(length(hit) == 1L, hit[1] > 0)
  modified <- gsub("oncoPredict::calcPhenotype", "matrix_calc", src, fixed = TRUE)
  eval(parse(text = modified), envir = pe)
}

load_blood_bundle <- function(resource, prefer_cache = TRUE) {
  out_base <- file.path(CONT, "blood_only_track", if (resource == "GDSC2") "GDSC2" else "CTRP2_matrix_v1")
  dir.create(out_base, recursive = TRUE, showWarnings = FALSE)
  cache_path <- file.path(out_base, "blood_only_resource_cache.rds")
  if (prefer_cache && file.exists(cache_path)) {
    b <- readRDS(cache_path)
    b$out_base <- out_base
    b$fingerprint$blood_run_script <- sha(file.path(CONT, "scripts/onco_blood_only_run_v2.R"))
    return(b)
  }
  r <- read_resource(resource)
  target <- read_target()
  blood_ids <- r$groups$cell_id[r$groups$is_hematologic %in% TRUE]
  stopifnot(length(blood_ids) >= 50)
  r$x <- r$x[, blood_ids, drop = FALSE]
  r$y <- r$y[blood_ids, , drop = FALSE]
  r$groups <- r$groups[match(blood_ids, r$groups$cell_id), , drop = FALSE]
  stopifnot(identical(colnames(r$x), rownames(r$y)), identical(colnames(r$x), r$groups$cell_id))
  fp <- list(
    track = "blood_only_hematopoietic_and_lymphoid_v2",
    resource = resource,
    implementation = "private_single_matrix_predictor_v2_blood_only",
    n_blood_rows = ncol(r$x),
    n_blood_groups = length(unique(r$groups$group_id)),
    blood_ids_sha256 = hash_object(blood_ids),
    resource_hashes = r$source_hashes,
    target_sha256 = target$sha256,
    common_script = sha(file.path(ROOT, "scripts/onco_common.R")),
    blood_run_script = sha(file.path(CONT, "scripts/onco_blood_only_run_v2.R")),
    protocol_sha256 = sha(file.path(ROOT, "protocol/frozen_protocol.json"))
  )
  list(r = r, target = target, blood_ids = blood_ids, fingerprint = fp, out_base = out_base)
}

run_one_cv_predict <- function(bundle, drug, force_predict, fast_predict) {
  r <- bundle$r
  target <- bundle$target
  fingerprint <- bundle$fingerprint
  OUT_BASE <- bundle$out_base
  stopifnot(drug %in% colnames(r$y))
  dd <- file.path(OUT_BASE, "drugs", slug(drug))
  dir.create(dd, recursive = TRUE, showWarnings = FALSE)

  keep_cells <- rownames(r$y)[is.finite(r$y[, drug])]
  d_groups <- r$groups[match(keep_cells, r$groups$cell_id), , drop = FALSE]
  n_blood_groups <- length(unique(d_groups$group_id))
  d_x <- r$x[, keep_cells, drop = FALSE]
  d_y <- r$y[keep_cells, drug, drop = FALSE]

  cv_file <- file.path(dd, "BLOOD_CV_ACCEPTANCE.json")
  if (n_blood_groups < 50L) {
    if (!file.exists(cv_file)) {
      write_json(list(
        drug_id = drug,
        resource = fingerprint$resource,
        status = "NOT_EVALUABLE_LT50_BLOOD_GROUPS",
        n_blood_rows = length(keep_cells),
        n_blood_independent_groups = n_blood_groups,
        blood_pass = FALSE,
        source_fingerprint = fingerprint,
        completed_utc = utc()
      ), cv_file)
      cat(utc(), "BLOOD_CV_SKIP_LT50", drug, n_blood_groups, "\n")
    }
    return(invisible("SKIP_LT50"))
  }

  if (file.exists(cv_file) && file.exists(file.path(dd, "oof_cell_average.tsv"))) {
    summ <- read_json(cv_file)
    blood_pass <- isTRUE(summ$blood_pass)
  } else {
    parts <- list()
    for (seed in c(20261124L, 20261125L, 20261126L)) {
      ff <- group_folds(keep_cells, r$groups, seed, 5L)
      for (k in 1:5) {
        teids <- ff$cell_id[ff$fold == k]
        trids <- ff$cell_id[ff$fold != k]
        stopifnot(!length(intersect(ff$group_id[ff$fold == k], ff$group_id[ff$fold != k])))
        pr <- fast_predict(d_x[, trids, drop = FALSE], d_y[trids, , drop = FALSE], d_x[, teids, drop = FALSE], "eb", NULL)
        parts[[paste(seed, k)]] <- data.frame(
          cell_id = teids,
          group_id = ff$group_id[ff$fold == k],
          seed = seed,
          fold = k,
          actual = d_y[teids, 1],
          predicted = pr$prediction[teids, 1],
          baseline = mean(d_y[trids, 1])
        )
      }
    }
    all_df <- do.call(rbind, parts)
    write_tsv(all_df, file.path(dd, "oof_all_repeats.tsv.gz"))
    agg <- aggregate(cbind(actual, predicted, baseline) ~ cell_id + group_id, all_df, mean)
    stopifnot(nrow(agg) == length(keep_cells))
    write_tsv(agg, file.path(dd, "oof_cell_average.tsv"))
    m <- metric_ci(agg)
    sp <- unname(m$point["spearman"])
    ci_lo <- unname(m$ci["spearman", 1])
    ci_hi <- unname(m$ci["spearman", 2])
    rmse <- unname(m$point["RMSE"])
    brmse <- unname(m$point["baseline_RMSE"])
    blood_pass <- is.finite(sp) && sp >= 0.30 && is.finite(ci_lo) && ci_lo > 0 && rmse < brmse

    summ <- list(
      drug_id = drug,
      resource = fingerprint$resource,
      status = if (blood_pass) "PASS_BLOOD_ONLY_CV" else "FAIL_BLOOD_ONLY_CV",
      training_cohort = "Hematopoietic_and_Lymphoid_ONLY",
      n_blood_rows = length(keep_cells),
      n_blood_independent_groups = n_blood_groups,
      metric = as.list(m$point),
      metric_ci95 = m$ci,
      spearman_ci95 = list(low = ci_lo, high = ci_hi),
      blood_pass = isTRUE(blood_pass),
      source_fingerprint = fingerprint,
      completed_utc = utc()
    )
    write_json(summ, cv_file)
    cat(utc(), "BLOOD_CV_DONE", drug, "sp=", round(sp, 4), "pass=", blood_pass, "\n")
    gc()
  }

  cs_file <- file.path(dd, "case_primary/CASE_SUMMARY.json")
  if ((blood_pass || force_predict) && !file.exists(cs_file)) {
    pr <- fast_predict(d_x, d_y, target$x, "eb", file.path(dd, "case_primary"))
    write_tsv(data.frame(sample_id = rownames(pr$prediction), prediction = pr$prediction[, 1]), file.path(dd, "case_primary/predictions.tsv"))
    cs <- case_summary(pr$prediction, target$contract)
    write_json(list(
      resource = fingerprint$resource,
      drug_id = drug,
      endpoint = r$cfg$endpoint,
      training_cohort = "Hematopoietic_and_Lymphoid_ONLY",
      blood_pass = isTRUE(blood_pass),
      case = cs,
      source_fingerprint = fingerprint,
      completed_utc = utc()
    ), cs_file)
    cat(utc(), "BLOOD_PREDICT_DONE", drug, "rank=", cs$case_rank, "dETP=", round(cs$case_minus_ETP_median, 4), "\n")
  }
  invisible("DONE")
}

run_one_stability <- function(bundle, drug, md, fast_predict) {
  r <- bundle$r
  target <- bundle$target
  fingerprint <- bundle$fingerprint
  OUT_BASE <- bundle$out_base
  stopifnot(drug %in% colnames(r$y))
  dd <- file.path(OUT_BASE, "drugs", slug(drug))
  dir.create(dd, recursive = TRUE, showWarnings = FALSE)
  st_file <- file.path(dd, "STABILITY_SUMMARY.json")
  if (file.exists(st_file)) {
    cat(utc(), "BLOOD_STABILITY_EXISTS", drug, "\n")
    return(invisible("EXISTS"))
  }

  keep_cells <- rownames(r$y)[is.finite(r$y[, drug])]
  d_groups <- r$groups[match(keep_cells, r$groups$cell_id), , drop = FALSE]
  n_blood_groups <- length(unique(d_groups$group_id))
  stopifnot(n_blood_groups >= 50L)
  d_x <- r$x[, keep_cells, drop = FALSE]
  d_y <- r$y[keep_cells, drug, drop = FALSE]

  id <- get_case_ids(target$contract)
  ids <- colnames(target$x)
  refs <- setdiff(ids, id$case)
  scenarios <- list(
    primary = list(ids = ids, batch = "eb", exclude = character()),
    qn = list(ids = ids, batch = "qn", exclude = character()),
    exclude_NPM1_LAMC3 = list(ids = ids, batch = "eb", exclude = c("NPM1", "LAMC3"))
  )
  for (z in refs) scenarios[[paste0("leaveout_", z)]] <- list(ids = setdiff(ids, z), batch = "eb", exclude = character())
  for (sp in c("BM", "PB")) {
    label <- if (sp == "BM") "bone marrow aspirate" else "peripheral blood"
    sub <- md$sample_id[md$specimen == label]
    scenarios[[paste0("specimen_", sp)]] <- list(ids = union(id$case, intersect(refs, sub)), batch = "eb", exclude = character())
  }
  set.seed(20261124L)
  other <- sort(setdiff(refs, id$etp))
  if (length(other) >= 6) scenarios$balanced <- list(ids = c(id$case, id$etp, sample(other, 6)), batch = "eb", exclude = character())

  stab <- list()
  for (nm in names(scenarios)) {
    s <- scenarios[[nm]]
    if (length(s$ids) < 10) {
      stab[[nm]] <- list(status = "NOT_EVALUABLE_MIN_NUM_SAMPLES_10", scenario = nm, n = length(s$ids))
    } else {
      pr <- fast_predict(d_x, d_y, target$x[, s$ids, drop = FALSE], s$batch, NULL, exclude = s$exclude)
      stab[[nm]] <- list(status = "COMPUTED", scenario = nm, n = length(s$ids), summary = case_summary(pr$prediction, target$contract))
    }
  }

  ug <- unique(d_groups$group_id)
  boots <- vector("list", 100L)
  for (b in 1:100) {
    set.seed(20261124L + b)
    bg <- sample(ug, length(ug), replace = TRUE)
    bi <- unlist(lapply(bg, function(g) which(d_groups$group_id == g)), use.names = FALSE)
    bx <- d_x[, bi, drop = FALSE]
    by <- d_y[bi, , drop = FALSE]
    colnames(bx) <- rownames(by) <- paste0("resample", seq_along(bi), "_", keep_cells[bi])
    pr <- fast_predict(bx, by, target$x, "eb", NULL)
    boots[[b]] <- case_summary(pr$prediction, target$contract)
    if (b %% 25L == 0L) gc()
  }
  composition <- stab[grepl("^leaveout_|^specimen_|^balanced$", names(stab))]
  directions <- vapply(composition, function(z) if (z$status == "COMPUTED") z$summary$direction_lower_than_ETP_median else NA, logical(1))
  bd <- vapply(boots, function(z) z$direction_lower_than_ETP_median, logical(1))
  bv <- vapply(boots, function(z) z$case_value, numeric(1))
  br <- vapply(boots, function(z) z$case_rank, numeric(1))
  write_json(list(
    drug_id = drug,
    resource = fingerprint$resource,
    training_cohort = "Hematopoietic_and_Lymphoid_ONLY",
    n_blood_rows = length(keep_cells),
    n_blood_independent_groups = n_blood_groups,
    reference_scenarios = stab,
    reference_composition_evaluable_n = sum(!is.na(directions)),
    reference_composition_direction_fraction = mean(directions, na.rm = TRUE),
    batch_qn_direction = stab$qn$summary$direction_lower_than_ETP_median,
    feature_dependency_exclude_NPM1_LAMC3_direction = stab$exclude_NPM1_LAMC3$summary$direction_lower_than_ETP_median,
    training_bootstrap_direction_fraction = mean(bd),
    training_bootstrap_case_value_interval95 = quantile(bv, c(0.025, 0.975)),
    training_bootstrap_case_ETP_rank_interval95 = quantile(br, c(0.025, 0.975)),
    bootstrap_n = 100L,
    threshold = 0.8,
    source_fingerprint = fingerprint,
    completed_utc = utc()
  ), st_file)
  cat(utc(), "BLOOD_STABILITY_DONE", drug, "ref=", round(mean(directions, na.rm = TRUE), 3), "boot=", round(mean(bd), 3), "\n")
  gc()
  invisible("DONE")
}

# ---- Dispatch by mode ----

if (mode == "prepare_cache") {
  stopifnot(length(args) >= 2, args[2] %in% c("GDSC2", "CTRP2"))
  resource <- args[2]
  bundle <- load_blood_bundle(resource, prefer_cache = FALSE)
  cache_path <- file.path(bundle$out_base, "blood_only_resource_cache.rds")
  save_rds(list(r = bundle$r, target = bundle$target, blood_ids = bundle$blood_ids, fingerprint = bundle$fingerprint), cache_path)
  write_json(list(
    status = "BLOOD_ONLY_CACHE_READY",
    utc = utc(),
    resource = resource,
    cache_path = cache_path,
    cache_sha256 = sha(cache_path),
    n_blood_rows = ncol(bundle$r$x),
    n_blood_groups = length(unique(bundle$r$groups$group_id)),
    n_drugs = ncol(bundle$r$y),
    source_fingerprint = bundle$fingerprint
  ), file.path(bundle$out_base, "BLOOD_ONLY_CACHE_RECEIPT.json"))
  cat(utc(), "BLOOD_CACHE_READY", resource, "rows=", ncol(bundle$r$x), "drugs=", ncol(bundle$r$y), "\n")
  quit(save = "no", status = 0L)
}

if (mode == "verify_equiv") {
  # Verify exact numerical equivalence between original wide-formula onco_predict
  # (already saved in GDSC2/drugs/ABT737_1910_1da31d7285/oof_cell_average.tsv)
  # and make_fast_matrix_predictor() on Blood-Only 5-fold x 3-repeat CV.
  bundle <- load_blood_bundle("GDSC2", prefer_cache = TRUE)
  r <- bundle$r
  ref_dir <- file.path(bundle$out_base, "drugs/ABT737_1910_1da31d7285")
  ref_cv <- read_json(file.path(ref_dir, "BLOOD_CV_ACCEPTANCE.json"))
  ref_oof <- read_tsv(file.path(ref_dir, "oof_cell_average.tsv"))
  drug <- ref_cv$drug_id
  stopifnot(!is.null(drug), drug %in% colnames(r$y))

  fast_predict <- make_fast_matrix_predictor()
  keep_cells <- rownames(r$y)[is.finite(r$y[, drug])]
  d_x <- r$x[, keep_cells, drop = FALSE]
  d_y <- r$y[keep_cells, drug, drop = FALSE]
  t0 <- proc.time()[3]
  parts <- list()
  for (seed in c(20261124L, 20261125L, 20261126L)) {
    ff <- group_folds(keep_cells, r$groups, seed, 5L)
    for (k in 1:5) {
      teids <- ff$cell_id[ff$fold == k]
      trids <- ff$cell_id[ff$fold != k]
      pr <- fast_predict(d_x[, trids, drop = FALSE], d_y[trids, , drop = FALSE], d_x[, teids, drop = FALSE], "eb", NULL)
      parts[[paste(seed, k)]] <- data.frame(
        cell_id = teids,
        group_id = ff$group_id[ff$fold == k],
        seed = seed,
        fold = k,
        actual = d_y[teids, 1],
        predicted = pr$prediction[teids, 1],
        baseline = mean(d_y[trids, 1])
      )
    }
  }
  elapsed_s <- unname(proc.time()[3] - t0)
  fast_all <- do.call(rbind, parts)
  fast_oof <- aggregate(cbind(actual, predicted, baseline) ~ cell_id + group_id, fast_all, mean)
  merged <- merge(ref_oof, fast_oof, by = c("cell_id", "group_id"), suffixes = c("_ref", "_fast"))
  stopifnot(nrow(merged) == nrow(ref_oof), nrow(merged) == nrow(fast_oof))
  max_pred_diff <- max(abs(merged$predicted_ref - merged$predicted_fast))
  max_act_diff <- max(abs(merged$actual_ref - merged$actual_fast))
  m <- metric_ci(fast_oof)
  sp_diff <- abs(unname(m$point["spearman"]) - unlist(ref_cv$metric$spearman))
  stopifnot(is.finite(max_pred_diff), max_pred_diff <= 1e-10, max_act_diff <= 1e-12)
  receipt_path <- file.path(CONT, "blood_only_track/BLOOD_MATRIX_EQUIV_RECEIPT.json")
  write_json(list(
    status = "PASS_BLOOD_MATRIX_EQUIVALENCE_VERIFIED",
    utc = utc(),
    reference_drug_id = drug,
    reference_dir = ref_dir,
    n_cells = nrow(merged),
    max_abs_oof_predicted_diff = max_pred_diff,
    max_abs_oof_actual_diff = max_act_diff,
    spearman_ref = ref_cv$metric$spearman,
    spearman_fast = unname(m$point["spearman"]),
    spearman_abs_diff = sp_diff,
    tolerance = 1e-10,
    fast_cv_elapsed_seconds = elapsed_s
  ), receipt_path)
  cat(utc(), "BLOOD_MATRIX_EQUIV_PASS", drug, "max_diff=", format(max_pred_diff, scientific = TRUE), "elapsed_s=", round(elapsed_s, 2), "\n")
  quit(save = "no", status = 0L)
}

if (mode == "domain") {
  stopifnot(length(args) >= 2, args[2] %in% c("GDSC2", "CTRP2"))
  resource <- args[2]
  bundle <- load_blood_bundle(resource, prefer_cache = TRUE)
  r <- bundle$r
  target <- bundle$target
  out <- file.path(bundle$out_base, "domain")
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  f <- training_features(r$x, target$x)
  tr <- r$x[f$genes, , drop = FALSE]
  te <- target$x[f$genes, , drop = FALSE]
  h <- getFromNamespace("homogenizeData", "oncoPredict")(
    testExprMat = te, trainExprMat = tr, batchCorrect = "eb", selection = 1, printOutput = FALSE
  )
  for (stage in c("before_correction", "after_correction")) {
    a <- if (stage == "before_correction") tr else h$train
    b <- if (stage == "before_correction") te else h$test
    mu <- rowMeans(a)
    ss <- sqrt(variance_rows(a))
    keep <- is.finite(ss) & ss > 0
    a <- a[keep, , drop = FALSE]
    b <- b[keep, , drop = FALSE]
    mu <- mu[keep]
    ss <- ss[keep]
    train <- t((a - mu) / ss)
    test <- t((b - mu) / ss)
    gr <- tcrossprod(train) / (nrow(train) - 1)
    eg <- eigen(gr, symmetric = TRUE)
    k <- min(20L, sum(eg$values > 1e-10))
    if (k < 2) stop("Insufficient PCA rank in blood-only domain")
    ev <- eg$values[seq_len(k)]
    u <- eg$vectors[, seq_len(k), drop = FALSE]
    load <- crossprod(train, u)
    load <- sweep(load, 2, sqrt(ev * (nrow(train) - 1)), "/")
    train_score <- train %*% load
    test_score <- test %*% load
    colnames(train_score) <- colnames(test_score) <- paste0("PC", seq_len(k))
    rownames(train_score) <- rownames(train)
    rownames(test_score) <- rownames(test)
    distance <- function(x, y) {
      d <- outer(rowSums(x * x), rowSums(y * y), "+") - 2 * tcrossprod(x, y)
      sqrt(pmax(d, 0))
    }
    dt <- distance(test_score, train_score)
    dd <- distance(train_score, train_score)
    groups <- r$groups$group_id[match(rownames(train), r$groups$cell_id)]
    dd[outer(groups, groups, "==")] <- Inf
    nearest <- apply(dt, 1, which.min)
    own_nn <- apply(dd, 1, min)
    target_nn <- apply(dt, 1, min)
    res_df <- data.frame(
      sample_id = rownames(test),
      stage = stage,
      nearest_training_id = rownames(train)[nearest],
      distance_PC20 = target_nn,
      training_leave_group_out_distance_percentile = vapply(target_nn, function(z) mean(own_nn <= z), numeric(1)),
      outside_training_leave_group_out_95 = target_nn > unname(quantile(own_nn, 0.95))
    )
    write_tsv(res_df, file.path(out, paste0(stage, "_target_neighbours.tsv")))
    write_tsv(data.frame(cell_id = rownames(train), group_id = groups, leave_group_out_nearest_distance = own_nn), file.path(out, paste0(stage, "_training_neighbours.tsv")))
    write_tsv(data.frame(id = rownames(train_score), kind = "training", train_score), file.path(out, paste0(stage, "_training_PC.tsv.gz")))
    write_tsv(data.frame(id = rownames(test_score), kind = "target", test_score), file.path(out, paste0(stage, "_target_PC.tsv")))
    rm(train, test, gr, eg, load); gc()
  }
  write_json(list(
    status = "BLOOD_ONLY_APPLICABILITY_DIAGNOSTICS_COMPUTED",
    utc = utc(),
    resource = resource,
    n_blood_training = ncol(r$x),
    n_blood_groups = length(unique(r$groups$group_id)),
    n_target = ncol(target$x),
    n_common_before_filter = nrow(f$ledger),
    source_fingerprint = bundle$fingerprint
  ), file.path(out, "DOMAIN_STATUS.json"))
  cat(utc(), "BLOOD_ONLY_DOMAIN_DONE", resource, "\n")
  quit(save = "no", status = 0L)
}

if (mode %in% c("cv_predict", "stability")) {
  stopifnot(length(args) >= 3, args[2] %in% c("GDSC2", "CTRP2"))
  resource <- args[2]
  force_predict <- "--force-predict" %in% args
  pos_args <- args[!startsWith(args, "--")]
  drug <- pos_args[3]
  bundle <- load_blood_bundle(resource, prefer_cache = TRUE)
  fast_predict <- make_fast_matrix_predictor()
  dd <- file.path(bundle$out_base, "drugs", slug(drug))
  dir.create(dd, recursive = TRUE, showWarnings = FALSE)
  tryCatch({
    if (mode == "cv_predict") {
      run_one_cv_predict(bundle, drug, force_predict, fast_predict)
    } else {
      md <- read_tsv(file.path(ROOT, "inputs/sample_manifest.tsv"))
      run_one_stability(bundle, drug, md, fast_predict)
    }
  }, error = function(e) {
    write_json(list(
      drug_id = drug,
      resource = resource,
      mode = mode,
      utc = utc(),
      status = "FAILED_NOT_BIOLOGICAL_NEGATIVE",
      error = conditionMessage(e),
      source_fingerprint = bundle$fingerprint
    ), file.path(dd, paste0(mode, "_FAILURE.json")))
    stop(e)
  })
  quit(save = "no", status = 0L)
}

if (mode %in% c("cv_predict_batch", "stability_batch")) {
  stopifnot(length(args) >= 3, args[2] %in% c("GDSC2", "CTRP2"))
  resource <- args[2]
  list_path <- args[3]
  stopifnot(file.exists(list_path))
  bundle <- load_blood_bundle(resource, prefer_cache = TRUE)
  fast_predict <- make_fast_matrix_predictor()
  tbl <- read.delim(list_path, sep = "\t", header = TRUE, check.names = FALSE, stringsAsFactors = FALSE)
  n_tot <- nrow(tbl)
  n_fail <- 0L
  md <- if (mode == "stability_batch") read_tsv(file.path(ROOT, "inputs/sample_manifest.tsv")) else NULL

  for (i in seq_len(n_tot)) {
    drug <- as.character(tbl$drug_id[i])
    dd <- file.path(bundle$out_base, "drugs", slug(drug))
    dir.create(dd, recursive = TRUE, showWarnings = FALSE)
    ok <- tryCatch({
      if (mode == "cv_predict_batch") {
        fp_flag <- toupper(as.character(tbl$force_predict[i])) %in% c("TRUE", "1", "T", "YES")
        run_one_cv_predict(bundle, drug, fp_flag, fast_predict)
      } else {
        run_one_stability(bundle, drug, md, fast_predict)
      }
      TRUE
    }, error = function(e) {
      write_json(list(
        drug_id = drug,
        resource = resource,
        mode = mode,
        utc = utc(),
        status = "FAILED_NOT_BIOLOGICAL_NEGATIVE",
        error = conditionMessage(e),
        source_fingerprint = bundle$fingerprint
      ), file.path(dd, paste0(sub("_batch$", "", mode), "_FAILURE.json")))
      cat(utc(), "ERROR_IN_BATCH", resource, drug, conditionMessage(e), "\n")
      FALSE
    })
    if (!ok) n_fail <- n_fail + 1L
  }
  cat(utc(), "BATCH_FINISHED", mode, resource, "total=", n_tot, "failed=", n_fail, "\n")
  quit(save = "no", status = if (n_fail > 0L) 1L else 0L)
}
