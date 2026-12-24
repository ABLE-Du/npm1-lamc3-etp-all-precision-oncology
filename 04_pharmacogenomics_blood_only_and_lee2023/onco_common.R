# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

# D602: frozen oncoPredict 1.3.1 adapter; no installation and no network calls.
options(stringsAsFactors=FALSE, warn=1)
ROOT <- Sys.getenv("SCH_ETP_01_PHASE6_ROOT", "./workspace/phase6_drug_prioritization_v1")
.libPaths(c(file.path(ROOT,"environment/R_library"),"./local_tools/R_libs/4.6",.libPaths()))
Sys.setenv(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
if (requireNamespace("RhpcBLASctl",quietly=TRUE)) {RhpcBLASctl::blas_set_num_threads(1);RhpcBLASctl::omp_set_num_threads(1)}
for (p in c("jsonlite","digest","data.table")) if (!requireNamespace(p,quietly=TRUE)) stop("Missing dependency: ",p)
utc <- function() format(Sys.time(),"%Y-%m-%dT%H:%M:%OS3Z",tz="UTC")
sha <- function(p) digest::digest(file=p,algo="sha256",serialize=FALSE)
hash_object <- function(x) digest::digest(x,algo="sha256",serialize=TRUE)
write_json <- function(x,p) {dir.create(dirname(p),recursive=TRUE,showWarnings=FALSE);tmp<-paste0(p,".tmp");jsonlite::write_json(x,tmp,auto_unbox=TRUE,pretty=TRUE,na="null",null="null",digits=16);if(file.exists(p))unlink(p);if(!file.rename(tmp,p))stop("Atomic JSON rename failed")}
read_json <- function(p) jsonlite::fromJSON(p,simplifyVector=TRUE)
write_tsv <- function(x,p) {dir.create(dirname(p),recursive=TRUE,showWarnings=FALSE);data.table::fwrite(x,p,sep="\t",na="NA",quote=FALSE)}
read_tsv <- function(p) as.data.frame(data.table::fread(p,sep="\t",check.names=FALSE))
save_rds <- function(x,p) {dir.create(dirname(p),recursive=TRUE,showWarnings=FALSE);tmp<-paste0(p,".tmp");saveRDS(x,tmp,compress=FALSE);if(file.exists(p))unlink(p);if(!file.rename(tmp,p))stop("Atomic RDS rename failed")}
slug <- function(x) paste0(gsub("[^A-Za-z0-9_.-]","_",substr(x,1,70)),"_",substr(hash_object(x),1,10))
require_onco <- function() {
 if (!requireNamespace("oncoPredict",quietly=TRUE)) stop("oncoPredict not available")
 if (as.character(utils::packageVersion("oncoPredict"))!="1.3.1") stop("Require exactly oncoPredict 1.3.1")
 if (!requireNamespace("sva",quietly=TRUE) || !requireNamespace("ridge",quietly=TRUE)) stop("Missing official-kernel dependency")
}
read_target <- function() {
 p<-file.path(ROOT,"inputs/case_reference_log2TPM_unique_symbol.tsv.gz")
 d<-read_tsv(p); ids<-as.character(d[[1]]);x<-as.matrix(d[,-1,drop=FALSE]);storage.mode(x)<-"double";rownames(x)<-ids
 stopifnot(!anyDuplicated(ids), !anyDuplicated(colnames(x)), all(is.finite(x)), all(x>=0),ncol(x)==25)
 ct<-read_json(file.path(ROOT,"inputs/INPUT_CONTRACT.json"))
 stopifnot(identical(colnames(x),ct$all_sample_ids))
 declared<-ct$sha256[["inputs\\case_reference_log2TPM_unique_symbol.tsv.gz"]]
 if(is.null(declared) || !identical(sha(p),declared))stop("Target matrix SHA does not match frozen input contract")
 list(x=x,contract=ct,path=p,sha256=sha(p))
}
read_resource <- function(resource) {
 specpath<-file.path(ROOT,"protocol/onco_resources_approved.json")
 z<-read_json(specpath);cfg<-z$resources[[resource]]
 if(is.null(cfg) || !isTRUE(cfg$approved)) stop("Resource scale/endpoint review not approved: ",resource)
 for(kind in c("expression","response")){pa<-cfg[[paste0(kind,"_path")]];expected<-cfg[[paste0(kind,"_sha256")]];if(is.null(expected)||!identical(sha(pa),expected))stop("Approved resource SHA mismatch: ",kind)}
 x<-as.matrix(readRDS(cfg$expression_path));y<-as.matrix(readRDS(cfg$response_path));storage.mode(x)<-"double";storage.mode(y)<-"double"
 if(is.null(rownames(x)) || is.null(colnames(x)) || is.null(rownames(y)) || is.null(colnames(y))) stop("Missing matrix names")
 if(anyDuplicated(rownames(x)) || anyDuplicated(colnames(x)) || anyDuplicated(rownames(y)) || anyDuplicated(colnames(y))) stop("Duplicate matrix identifiers require explicit reviewed resolution")
 if(!all(is.finite(x))) stop("Non-finite training expression")
 if(cfg$expression_transform=="log2p1") {if(any(x<0))stop("Negative TPM");x<-log2(x+1)} else if(cfg$expression_transform!="identity") stop("Unsupported transform")
 if(cfg$response_transform!="identity")stop("Frozen response transform is identity")
 if(!is.null(cfg$excluded_drug_ids)){exclude_drugs<-unlist(cfg$excluded_drug_ids,use.names=FALSE);if(!all(exclude_drugs %in%colnames(y)))stop("Excluded drug IDs not found in actual resource");y<-y[,setdiff(colnames(y),exclude_drugs),drop=FALSE]}
 ids<-sort(intersect(colnames(x),rownames(y)));x<-x[,ids,drop=FALSE];y<-y[ids,,drop=FALSE]
 if(length(ids)<100)stop("Fewer than 100 matched lines")
 groups<-data.frame(cell_id=ids,group_id=ids,lineage=NA_character_,is_hematologic=NA)
 if(!is.null(cfg$metadata_path) && !is.na(cfg$metadata_path) && file.exists(cfg$metadata_path)) {
  if(is.null(cfg$metadata_sha256)||!identical(sha(cfg$metadata_path),cfg$metadata_sha256))stop("Identity metadata hash mismatch")
  md<-read_tsv(cfg$metadata_path);stopifnot(all(c("cell_id","group_id","lineage","is_hematologic","training_eligible") %in%names(md)),!anyDuplicated(md$cell_id))
  ii<-match(ids,md$cell_id);if(anyNA(ii))stop("Incomplete cell-line grouping metadata")
  good<-md$training_eligible[ii] %in%TRUE;ids<-ids[good];x<-x[,ids,drop=FALSE];y<-y[ids,,drop=FALSE];ii<-ii[good];groups<-md[ii,c("cell_id","group_id","lineage","is_hematologic")]
  if(anyNA(groups$group_id)||any(!nzchar(groups$group_id)))stop("Missing grouping identifier")
 } else stop("Official cell-line identity audit must be supplied before model fitting")
 list(x=x,y=y,groups=groups,cfg=cfg,source_hashes=list(expression=sha(cfg$expression_path),response=sha(cfg$response_path),spec=sha(specpath)))
}
variance_rows <- function(x) {if(ncol(x)<2)stop("Variance requires >=2 training samples");apply(x,1,stats::var)}
training_features <- function(train,test,drop_fraction=.2,exclude=character()) {
 common<-sort(setdiff(intersect(rownames(train),rownames(test)),exclude));if(length(common)<100)stop("Fewer than 100 shared genes")
 v<-variance_rows(train[common,,drop=FALSE]);ord<-order(v,common);ndrop<-floor(length(common)*drop_fraction);keep<-rep(TRUE,length(common));if(ndrop>0)keep[ord[seq_len(ndrop)]]<-FALSE;keep<-keep & is.finite(v) & v>0
 if(sum(keep)<100)stop("Fewer than 100 variable retained genes")
 list(genes=common[keep],ledger=data.frame(gene=common,train_variance=v,external_keep=keep,rule="train-only bottom20%; zero/nonfinite excluded"))
}
official_args <- function(train,y,test,batch) list(trainingExprData=train,trainingPtype=y,testExprData=test,batchCorrect=batch,powerTransformPhenotype=FALSE,removeLowVaryingGenes=0,minNumSamples=10,selection=1,printOutput=FALSE,pcr=FALSE,removeLowVaringGenesFrom="rawData",report_pc=FALSE,cc=FALSE,percent=80,rsq=FALSE,folder=FALSE,parallel=FALSE,cores=1)
# Each preprocessing call receives current TRAIN X and unlabelled TEST X only.
# The untouched official homogenizeData is invoked once; official calcPhenotype
# then receives its outputs with batchCorrect='none'. Direct-call equivalence is tested.
onco_predict <- function(train,y,test,batch="eb",ledger_dir=NULL,exclude=character(),test_label_guard=NULL) {
 require_onco();stopifnot(is.matrix(train),is.matrix(test),is.matrix(y),ncol(train)>=10,ncol(test)>=10)
 if(!is.null(test_label_guard))stop("Held-out response must never enter the prediction function")
 stopifnot(identical(colnames(train),rownames(y)),!anyDuplicated(colnames(train)),!anyDuplicated(colnames(test)),!anyDuplicated(rownames(train)),!anyDuplicated(rownames(test)),all(is.finite(train)),all(is.finite(test)))
 f<-training_features(train,test,exclude=exclude);tr<-train[f$genes,,drop=FALSE];te<-test[f$genes,,drop=FALSE]
 preprocess<-getFromNamespace("homogenizeData","oncoPredict");tm<-proc.time()[[3]]
 h<-preprocess(testExprMat=te,trainExprMat=tr,batchCorrect=batch,selection=1,printOutput=FALSE)
 pred<-do.call(oncoPredict::calcPhenotype,official_args(h$train,y,h$test,"none"))
 if(!all(is.finite(pred)) || !identical(rownames(pred),colnames(test))) stop("Prediction nonfinite/order violation")
 f$ledger$homogenize_keep<-f$ledger$gene %in%rownames(h$train)
 final<-list()
 for(drug in colnames(y)) {
  ii<-which(is.finite(y[,drug]));z<-h$train[,ii,drop=FALSE];cs<-rowSums(z);vv<-variance_rows(z)
  final[[drug]]<-data.frame(drug=drug,gene=rownames(z),colsum=cs,variance=vv,official_final_keep=cs!=0 & vv>0)
 }
 info<-list(utc=utc(),batch=batch,method="official homogenizeData then unmodified calcPhenotype(batchCorrect=none)",transductive=batch %in%c("eb","qn"),n_train=ncol(train),n_test=ncol(test),n_shared=nrow(f$ledger),n_external_keep=length(f$genes),n_after_homogenize=nrow(h$train),feature_hash=hash_object(f$genes),train_ids=colnames(train),test_ids=colnames(test),elapsed_seconds=proc.time()[[3]]-tm,oncoPredict=as.character(utils::packageVersion("oncoPredict")))
 if(!is.null(ledger_dir)) {write_tsv(f$ledger,file.path(ledger_dir,"feature_ledger.tsv.gz"));write_tsv(do.call(rbind,final),file.path(ledger_dir,"official_final_features.tsv.gz"));write_json(info,file.path(ledger_dir,"call.json"))}
 list(prediction=pred,info=info,features=f$genes)
}
group_folds <- function(ids,groups,seed,k=5) {
 gg<-groups[match(ids,groups$cell_id),,drop=FALSE];stopifnot(!anyNA(gg$group_id));set.seed(seed)
 ug<-sort(unique(gg$group_id));ug<-sample(ug,length(ug));sizes<-table(gg$group_id);load<-rep(0,k);assign<-setNames(integer(length(ug)),ug)
 for(g in ug){f<-which.min(load);assign[g]<-f;load[f]<-load[f]+sizes[g]}
 data.frame(cell_id=ids,group_id=gg$group_id,fold=unname(assign[gg$group_id]),seed=seed)
}
metric <- function(y,p,b) {
 ok<-is.finite(y)&is.finite(p)&is.finite(b);y<-y[ok];p<-p[ok];b<-b[ok]
 calibration<-if(length(y)>2 && sd(p)>0)coef(lm(y~p)) else c(NA_real_,NA_real_)
 c(n=length(y),spearman=if(length(y)>2 && sd(y)>0 && sd(p)>0) suppressWarnings(cor(y,p,method="spearman")) else NA_real_,RMSE=sqrt(mean((p-y)^2)),MAE=mean(abs(p-y)),R2=if(sum((y-mean(y))^2)>0)1-sum((y-p)^2)/sum((y-mean(y))^2) else NA_real_,baseline_RMSE=sqrt(mean((b-y)^2)),calibration_intercept=unname(calibration[1]),calibration_slope=unname(calibration[2]))
}
metric_ci <- function(d,seed=20261124L,B=1000L) {
 set.seed(seed);u<-unique(d$group_id);vals<-replicate(B,{g<-sample(u,length(u),replace=TRUE);ix<-unlist(lapply(g,function(z)which(d$group_id==z)),use.names=FALSE);metric(d$actual[ix],d$predicted[ix],d$baseline[ix])})
 out<-metric(d$actual,d$predicted,d$baseline);ci<-t(apply(vals,1,quantile,probs=c(.025,.975),na.rm=TRUE));list(point=out,ci=ci)
}
get_case_ids <- function(contract) {
 id<-contract$case_sample_id;etp<-unlist(contract$ETP_sample_ids,use.names=FALSE)
 if(length(id)!=1 || length(etp)!=6)stop("Input contract requires case_sample_id and six ETP_sample_ids")
 list(case=id,etp=etp)
}
case_summary <- function(pred,contract) {
 ids<-get_case_ids(contract);pp<-pred[,1];names(pp)<-rownames(pred);etp<-intersect(ids$etp,names(pp))
 if(!ids$case %in% names(pp) || !length(etp))stop("Missing case/ETP in prediction")
 z<-pp[c(ids$case,etp)];r<-rank(z,ties.method="average")[1]
 tall<-intersect(unlist(contract$TALL_sample_ids,use.names=FALSE),names(pp));tv<-pp[c(ids$case,tall)]
 list(case_value=unname(pp[ids$case]),ETP_median=unname(median(pp[etp])),case_minus_ETP_median=unname(pp[ids$case]-median(pp[etp])),case_rank=unname(r),rank_denominator=length(z),direction_lower_than_ETP_median=isTRUE(pp[ids$case]<median(pp[etp])),TALL_median=if(length(tall))unname(median(pp[tall])) else NA_real_,case_minus_TALL_median=if(length(tall))unname(pp[ids$case]-median(pp[tall])) else NA_real_,case_rank_among_TALL=unname(rank(tv,ties.method="average")[1]),TALL_rank_denominator=length(tv),case_rank_among_all=unname(rank(pp,ties.method="average")[ids$case]),all_rank_denominator=length(pp))
}
