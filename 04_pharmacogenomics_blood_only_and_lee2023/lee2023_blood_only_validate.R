# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

# D604 Blood-Only (Hematopoietic and Lymphoid Trained) External Measured-LC50 Validation on Lee et al. (2023).
# Mirrors d604_lee_external_validate_v2.R strictly (same 711 patients, real measured LC50, zero imputation/tuning),
# except restricts training cell lines to is_hematologic %in% TRUE for an unbiased head-to-head benchmark vs Pan-Cancer.

options(stringsAsFactors = FALSE, warn = 1)
args <- commandArgs(trailingOnly = TRUE)
resource <- if (length(args) >= 1) args[1] else "GDSC2"
stopifnot(resource %in% c("GDSC2", "CTRP2"))

ROOT <- "./workspace/phase6_drug_prioritization_v1"
CONT <- file.path(ROOT, "continuation_v2")
OUT <- file.path(CONT, "blood_only_track/lee_validation", resource)
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

source(file.path(ROOT, "scripts/onco_common.R"))
require_onco()

if (resource == "CTRP2") {
  acc_p <- file.path(CONT, "oncopredict/D602_CTRP2_MATRIX_V1_PILOT_INDEPENDENT_ACCEPTANCE.json")
  if (!file.exists(acc_p) || !isTRUE(read_json(acc_p)$allow_formal_run)) {
    stop("CTRP2 matrix_v1 acceptance required")
  }
  source(file.path(ROOT, "scripts/onco_matrix_ridge.R"))
  audit_dir <- file.path(OUT, "ctrp_matrix_kernel_audit")
  onco_predict <- make_matrix_predictor(audit_dir)
}

proto_path <- file.path(ROOT, "protocol/frozen_protocol.json")
amend_path <- file.path(ROOT, "protocol/external_transform_amendment.json")
zip_path <- file.path(ROOT, "resources/lee/pharmacotyping_ped_rnaseq_fpkm.zip")
xlsx_path <- file.path(CONT, "lee_acquisition/41591_2022_2112_MOESM3_ESM.xlsx")
ledger_path <- file.path(ROOT, "04_external/lee_gene_annotation_ledger.tsv")
map_path <- file.path(CONT, "d604_lee_audit/lee_to_model_drug_map.tsv")
long_path <- file.path(CONT, "d604_lee_audit/lee_measured_lc50_long.tsv.gz")

stopifnot(
  sha(proto_path) == "ab57e7dcfe19123fa1b791d4666ca4e64724416311c61dd2da0a12828fc4d26e",
  sha(zip_path) == "edd647d1cc36b3203fdfe52388115c75b42243e2fc93f2a7d4a3c30f4b1ec8ca",
  file.exists(xlsx_path), file.exists(ledger_path), file.exists(map_path), file.exists(long_path)
)

tmp_dir <- tempfile("lee_fpkm_bo_")
dir.create(tmp_dir)
on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)
unzip(zip_path, exdir = tmp_dir)
fpkm_df <- data.table::fread(file.path(tmp_dir, "pharmacotyping_ped_rnaseq_fpkm_ALLids_0823.csv"), check.names = FALSE)
ledger <- read_tsv(ledger_path)
stopifnot(nrow(fpkm_df) == nrow(ledger), identical(fpkm_df$GeneID, ledger$source_gene_id))

keep_gene <- ledger$strict_joint_mapping %in% c(TRUE, "True", "TRUE")
raw_mat <- as.matrix(fpkm_df[, -(1:2), with = FALSE])
storage.mode(raw_mat) <- "double"
col_sums <- colSums(raw_mat)
panel_pm <- sweep(raw_mat, 2, col_sums, FUN = "/") * 1e6
mat_primary <- log2(raw_mat[keep_gene, , drop = FALSE] + 1)
mat_secondary <- log2(panel_pm[keep_gene, , drop = FALSE] + 1)
rownames(mat_primary) <- rownames(mat_secondary) <- ledger$source_symbol[keep_gene]

res <- read_resource(resource)
blood_ids <- res$groups$cell_id[res$groups$is_hematologic %in% TRUE]
res$x <- res$x[, blood_ids, drop = FALSE]
res$y <- res$y[blood_ids, , drop = FALSE]
res$groups <- res$groups[match(blood_ids, res$groups$cell_id), , drop = FALSE]

drug_map <- read_tsv(map_path)
col_key <- if (resource == "GDSC2") "GDSC2_drug_id" else "CTRP2_drug_id"
eval_rows <- drug_map[!is.na(drug_map[[col_key]]) & nzchar(drug_map[[col_key]]) & drug_map[[col_key]] != "NA", , drop = FALSE]

lc50_long <- read_tsv(long_path)
lc50_long$in_fpkm_712 <- lc50_long$in_fpkm_712 %in% c(TRUE, "True", "TRUE")
lc50_long$is_T_ALL <- lc50_long$is_T_ALL %in% c(TRUE, "True", "TRUE")
lc50_long$is_ETP <- lc50_long$is_ETP %in% c(TRUE, "True", "TRUE")
lc50_long$boundary_min_cluster <- lc50_long$boundary_min_cluster %in% c(TRUE, "True", "TRUE")
lc50_long$boundary_max_cluster <- lc50_long$boundary_max_cluster %in% c(TRUE, "True", "TRUE")

boot_spearman <- function(x_pred, y_obs, seed = 20261124L, B = 1000L) {
  ok <- is.finite(x_pred) & is.finite(y_obs)
  x_pred <- x_pred[ok]; y_obs <- y_obs[ok]; n <- length(x_pred)
  if (n < 3 || sd(x_pred) == 0 || sd(y_obs) == 0) {
    return(list(n = n, spearman = NA_real_, ci_low = NA_real_, ci_high = NA_real_, p_value = NA_real_, pearson_log10 = NA_real_))
  }
  ct <- suppressWarnings(cor.test(x_pred, y_obs, method = "spearman", exact = FALSE))
  set.seed(seed)
  vals <- replicate(B, {
    ix <- sample.int(n, n, replace = TRUE)
    if (sd(x_pred[ix]) == 0 || sd(y_obs[ix]) == 0) NA_real_ else suppressWarnings(cor(x_pred[ix], y_obs[ix], method = "spearman"))
  })
  qs <- quantile(vals, c(0.025, 0.975), na.rm = TRUE)
  log_y <- ifelse(y_obs > 0, log10(y_obs), NA_real_)
  pr <- if (sum(is.finite(log_y)) >= 3 && sd(log_y, na.rm = TRUE) > 0) suppressWarnings(cor(x_pred[is.finite(log_y)], log_y[is.finite(log_y)], method = "pearson")) else NA_real_
  list(n = n, spearman = unname(ct$estimate), ci_low = unname(qs[1]), ci_high = unname(qs[2]), p_value = unname(ct$p.value), pearson_log10 = pr)
}

summary_rows <- list()
for (i in seq_len(nrow(eval_rows))) {
  lee_col <- eval_rows$lee_drug_column[i]
  lee_name <- eval_rows$lee_base_name[i]
  drug_id <- eval_rows[[col_key]][i]
  valid_ids <- rownames(res$y)[is.finite(res$y[, drug_id])]
  n_blood_train <- length(valid_ids)
  tr_x <- res$x[, valid_ids, drop = FALSE]
  tr_y <- res$y[valid_ids, drug_id, drop = FALSE]

  for (scale_name in c("log2_FPKM_plus1_primary", "log2_panel_rescaled_sensitivity")) {
    te_mat <- if (scale_name == "log2_FPKM_plus1_primary") mat_primary else mat_secondary
    shared_genes <- sort(intersect(rownames(tr_x), rownames(te_mat)))
    pred_dir <- file.path(OUT, slug(drug_id), scale_name)
    pred_file <- file.path(pred_dir, "lee_712_predictions.tsv")
    if (file.exists(pred_file)) {
      pred_df <- read_tsv(pred_file)
      pred_vec <- setNames(as.numeric(pred_df$predicted_native_endpoint), pred_df$sample_id)
    } else {
      cat(utc(), "Blood-Only Lee predict:", resource, drug_id, "(n_blood_train=", n_blood_train, ",", scale_name, ")\n")
      pr <- onco_predict(tr_x[shared_genes, , drop = FALSE], tr_y, te_mat[shared_genes, , drop = FALSE], batch = "eb", ledger_dir = pred_dir)
      pred_vec <- setNames(as.numeric(pr$prediction[, 1]), rownames(pr$prediction))
      write_tsv(data.frame(sample_id = names(pred_vec), predicted_native_endpoint = unname(pred_vec)), pred_file)
      gc()
    }
    sub_lc50 <- lc50_long[lc50_long$drug_column == lee_col & lc50_long$in_fpkm_712, , drop = FALSE]
    sub_lc50$predicted <- unname(pred_vec[sub_lc50$Patient_ID])
    stopifnot(all(is.finite(sub_lc50$predicted)))

    subgroups <- list(ALL = rep(TRUE, nrow(sub_lc50)), B_ALL = sub_lc50$Immunophenotype == "B", T_ALL = sub_lc50$is_T_ALL, ETP = sub_lc50$is_ETP)
    for (sg_name in names(subgroups)) {
      df_sg <- sub_lc50[subgroups[[sg_name]], , drop = FALSE]
      n_meas <- nrow(df_sg)
      res_all <- boot_spearman(df_sg$predicted, df_sg$lc50_value, seed = 20261124L)
      df_int <- df_sg[!(df_sg$boundary_min_cluster | df_sg$boundary_max_cluster), , drop = FALSE]
      res_int <- boot_spearman(df_int$predicted, df_int$lc50_value, seed = 20261125L)
      scope_label <- if (sg_name == "T_ALL") { if (n_meas >= 20) "FORMAL_TALL_SUBGROUP_GE20" else "DESCRIPTIVE_ONLY_TALL_LT20" } else if (sg_name == "ETP") "DESCRIPTIVE_ONLY_ETP_LT20" else if (sg_name == "ALL") { if (n_meas >= 20) "FORMAL_ALL_COHORT" else "DESCRIPTIVE_ONLY_LT20" } else { if (n_meas >= 20) "SUPPORTIVE_BALL_SUBGROUP" else "DESCRIPTIVE_ONLY_LT20" }
      summary_rows[[length(summary_rows) + 1L]] <- data.frame(
        resource = resource, model_drug_id = drug_id, lee_drug_column = lee_col, lee_base_name = lee_name,
        n_blood_train = n_blood_train, expression_scale = scale_name, subgroup = sg_name, evaluation_scope = scope_label,
        n_shared_genes = length(shared_genes), n_paired_measured = n_meas,
        n_interior_uncensored = nrow(df_int),
        spearman_all_measured = res_all$spearman, spearman_CI95_low = res_all$ci_low, spearman_CI95_high = res_all$ci_high,
        spearman_p_value = res_all$p_value, pearson_log10_LC50 = res_all$pearson_log10,
        spearman_interior_uncensored = res_int$spearman,
        positive_concordance_CI_gt_0 = isTRUE(is.finite(res_all$ci_low) && res_all$ci_low > 0)
      )
    }
  }
}

out_df <- do.call(rbind, summary_rows)
out_tsv <- file.path(OUT, paste0("lee_blood_only_validation_", resource, ".tsv"))
write_tsv(out_df, out_tsv)
write_json(list(
  utc = utc(),
  status = "PASS_LEE_BLOOD_ONLY_VALIDATION_NO_TUNING",
  resource = resource,
  n_drugs_evaluated = nrow(eval_rows),
  n_summary_rows = nrow(out_df),
  output_tsv = out_tsv,
  output_sha256 = sha(out_tsv)
), file.path(OUT, paste0("D604_LEE_BLOOD_ONLY_ACCEPTANCE_", resource, ".json")))
cat(utc(), "COMPLETED Blood-Only Lee validation:", resource, "rows=", nrow(out_df), "\n")
