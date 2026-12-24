# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

suppressPackageStartupMessages(library(edgeR))
P <- Sys.getenv('PHASE2_ROOT', './workspace/phase2_driver_20261117')
set.seed(20261117)
x <- read.delim(gzfile(file.path(P,'inputs/GSE274558_NPM1_raw_count.txt.gz')),row.names=1,check.names=FALSE)
stopifnot(identical(colnames(x),c(paste0('WT',1:3),paste0('NM',1:3),paste0('NC',1:3))),all(as.matrix(x)>=0),all(as.matrix(x)==round(as.matrix(x))))
group<-factor(c(rep('WT',3),rep('NM',3),rep('NC',3)),levels=c('WT','NM','NC'))
fit_model<-function(cols,label){
 g<-droplevels(group[cols]);design<-model.matrix(~0+g);colnames(design)<-levels(g)
 y<-DGEList(x[,cols]);keep<-filterByExpr(y,design=design);y<-y[keep,,keep.lib.sizes=FALSE];y<-calcNormFactors(y,method='TMM');y<-estimateDisp(y,design,robust=TRUE);fit<-glmQLFit(y,design,robust=TRUE)
 out<-list()
 for (name in c('NM','NC')){
  contrast<-setNames(rep(0,3),colnames(design));contrast[name]<-1;contrast['WT']<--1
  test<-glmQLFTest(fit,contrast=contrast);tab<-topTags(test,n=Inf,sort.by='none')$table
  z<-data.frame(mouse_gene_id=rownames(x),contrast=if(name=='NM')'NPM1_MLF1_vs_vector' else 'NPM1_CCDC28A_vs_vector',analysis=label,eligible=keep)
  z<-cbind(z,tab[match(rownames(x),rownames(tab)),,drop=FALSE]);rownames(z)<-NULL;z$selected<-!is.na(z$FDR)&z$FDR<=0.05&abs(z$logFC)>=1;out[[name]]<-z
 }
 if(label=='full'){
  write.table(data.frame(sample=colnames(y),group=g,library_size=y$samples$lib.size,TMM=y$samples$norm.factors),file.path(P,'tables/mouse_library_normalization.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
  write.table(cpm(y,log=TRUE,prior.count=2),file.path(P,'tables/mouse_TMM_logCPM.tsv'),sep='\t',col.names=NA,quote=FALSE)
  pdf(file.path(P,'figures/mouse_edgeR_diagnostics.pdf'));plotMDS(y,labels=colnames(y),col=as.integer(g));plotBCV(y);plotQLDisp(fit);dev.off()
 }
 do.call(rbind,out)
}
full<-fit_model(seq_len(9),'full');write.table(full,file.path(P,'tables/mouse_DE_by_contrast.tsv'),sep='\t',row.names=FALSE,quote=FALSE,na='NA')
loo<-do.call(rbind,lapply(seq_len(9),function(i)fit_model(setdiff(seq_len(9),i),paste0('leave_out_',colnames(x)[i]))))
write.table(loo,file.path(P,'tables/mouse_LOO_all_effects.tsv.gz'),sep='\t',row.names=FALSE,quote=FALSE,na='NA')
# Output is plain TSV despite legacy suffix; normalize filename to avoid false gzip claims.
file.rename(file.path(P,'tables/mouse_LOO_all_effects.tsv.gz'),file.path(P,'tables/mouse_LOO_all_effects.tsv'))
capture.output(sessionInfo(),file=file.path(P,'logs/mouse_edgeR_sessionInfo.txt'))
writeLines(c('Design: ~0+group; no documented identifiable batch/sex/donor covariates in GEO sample sheet.','Each column is a submitted sample; no inferred pairing. NM and NC share the three WT controls.','Full and LOO use independently recomputed filterByExpr, TMM, robust dispersion and robust QL.','LOO includes all nine omitted samples; omitted other-fusion samples can alter shared dispersion.'),file.path(P,'logs/mouse_design_notes.txt'))
print(aggregate(selected~contrast,full,sum))
