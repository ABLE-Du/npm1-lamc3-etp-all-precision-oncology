# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

P<-Sys.getenv('PHASE2_ROOT', './workspace/phase2_driver_20261117')
.libPaths(c(file.path(P,'tools/R_lib'),.libPaths()))
suppressPackageStartupMessages(library(tximport));suppressPackageStartupMessages(library(edgeR))
meta<-read.delim(file.path(P,'metadata/GSE111178_run_manifest.tsv'),check.names=FALSE)
meta<-meta[tolower(as.character(meta$included))=='true',];stopifnot(nrow(meta)==12,!anyDuplicated(meta$GSM))
files<-setNames(file.path(P,'public_raw/GSE111178',meta$GSM,'salmon_quant/quant.sf'),meta$GSM);stopifnot(all(file.exists(files)))
map<-read.delim(file.path(P,'inputs/transcript_gene_map.tsv'),header=FALSE,col.names=c('tx','gene'))
txi<-tximport(files,type='salmon',tx2gene=map,countsFromAbundance='no')
write.table(txi$counts,file.path(P,'tables/GSE111178_gene_estimated_counts.tsv'),sep='\t',col.names=NA,quote=FALSE)
write.table(txi$abundance,file.path(P,'tables/GSE111178_gene_TPM.tsv'),sep='\t',col.names=NA,quote=FALSE)
write.table(txi$length,file.path(P,'tables/GSE111178_gene_effective_lengths.tsv'),sep='\t',col.names=NA,quote=FALSE)
results<-list();lcpm<-list()
for(cl in c('O3','IMS')){
 use<-grepl(paste0('^',cl,'_'),meta$analysis_group);group<-factor(sub(paste0(cl,'_'),'',meta$analysis_group[use]),levels=c('DMSO','dTAG'));stopifnot(all(table(group)==3))
 cts<-txi$counts[,use];len<-txi$length[,use];design<-model.matrix(~group)
 y<-DGEList(cts);keep<-filterByExpr(y,design=design);cts<-cts[keep,,drop=FALSE];len<-len[keep,,drop=FALSE];stopifnot(all(is.finite(len)),all(len>0))
 normMat<-len/exp(rowMeans(log(len)));normCts<-cts/normMat;effLib<-calcNormFactors(normCts)*colSums(normCts)
 offset<-sweep(log(normMat),2,log(effLib),'+');y<-DGEList(cts);y<-scaleOffset(y,offset);y<-estimateDisp(y,design,robust=TRUE);fit<-glmQLFit(y,design,robust=TRUE);test<-glmQLFTest(fit,coef=2)
 tab<-topTags(test,n=Inf,sort.by='none')$table;full<-data.frame(gene_id=rownames(txi$counts),cell_line=cl,eligible=keep);full<-cbind(full,tab[match(full$gene_id,rownames(tab)),,drop=FALSE]);rownames(full)<-NULL;full$maintenance_down<-!is.na(full$FDR)&full$FDR<=.05&full$logFC<=-.5;results[[cl]]<-full
 write.table(cpm(y,log=TRUE,prior.count=2),file.path(P,paste0('tables/GSE111178_',cl,'_offset_logCPM.tsv')),sep='\t',col.names=NA,quote=FALSE)
 pdf(file.path(P,paste0('figures/GSE111178_',cl,'_diagnostics.pdf')));plotMDS(y,labels=meta$GSM[use],col=as.integer(group));plotBCV(y);plotQLDisp(fit);dev.off()
}
ans<-do.call(rbind,results);write.table(ans,file.path(P,'tables/NPM1c_6h_effects_by_cellline.tsv'),sep='\t',row.names=FALSE,quote=FALSE,na='NA')
common<-intersect(results$O3$gene_id[results$O3$maintenance_down],results$IMS$gene_id[results$IMS$maintenance_down]);core<-data.frame(gene_id=common,signature='strict_shared_NPM1c_maintenance',direction='positive_presence_maintenance',definition='both lines dTAG_vs_DMSO FDR<=0.05 and logFC<=-0.5');write.table(core,file.path(P,'tables/NPM1c_maintenance_signature.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
capture.output(sessionInfo(),file=file.path(P,'logs/degron_edgeR_sessionInfo.txt'));print(aggregate(maintenance_down~cell_line,ans,sum));print(length(common))
