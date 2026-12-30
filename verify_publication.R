#!/usr/bin/env Rscript
# Independent arithmetic, first-event risk set, precision and pairing checks. Base R.
args <- commandArgs(trailingOnly=TRUE)
folder <- if(length(args)) args[1] else "publication/results"
read_table <- function(name) read.csv(file.path(folder, paste0(name,".csv")),stringsAsFactors=FALSE)
results <- list()
check <- function(label, independently, reported, tol=1e-6) {
  stopifnot(length(independently)==length(reported),length(reported)>0)
  delta <- abs(independently-reported)
  results[[length(results)+1]] <<- data.frame(check=label,n=length(delta),max_abs_error=max(delta),
    tolerance=tol,pass=all(is.finite(delta)) && all(delta<=tol))
}
key <- function(z) paste(z$batch,z$draw,z$variant,z$replica,sep="/")
compare <- function(x, name) {
  a <- x[x$arm!="control",]
  b <- x[x$arm=="control",]
  stopifnot(!anyDuplicated(key(a)), !anyDuplicated(key(b)), setequal(key(a),key(b)))
  b <- b[match(key(a),key(b)),]
  check(paste(name,"episode partition"), x$event_count+x$home_count,x$latent_count)
  check(paste(name,"attendance"),x$event_count/x$latent_count,x$attended_episode_share)
  check(paste(name,"rate"),x$event_count/x$person_years,x$rate)
  check(paste(name,"eligible"),a$safety_n,b$safety_n)
  check(paste(name,"years"),a$person_years,b$person_years)
  check(paste(name,"rate ratio"),a$event_count*b$person_years/b$event_count/a$person_years,a$rate_ratio)
  check(paste(name,"excess signal"),a$signal_risk-b$signal_risk,a$excess_signal_pp)
  check(paste(name,"avoidance"),100*(b$rate-a$rate),a$events_avoided_per_100py)
  a$joint <- (a$rate_ratio<=.75 & a$excess_signal_pp<=5)
  a$vascular_rr <- (a$latent_count/a$person_years)/(b$latent_count/b$person_years)
  a$control_rate <- b$event_count/b$person_years
  a$control_signal_risk <- b$signal_risk
  a$excess_latent_pp <- a$latent_signal_risk-b$latent_signal_risk
  a$delta_acs_rate <- a$acs_count/a$person_years-b$acs_count/b$person_years
  a$delta_home_pain_days <- a$home_pain_days_py-b$home_pain_days_py
  a$delta_attended_pp <- 100*(a$event_count/a$latent_count-b$event_count/b$latent_count)
  a$delta_hu_policy_loss_pp <- a$pct_hu_policy_lost-b$pct_hu_policy_lost
  for(k in c("anc","plt","retic")) {
    a[[paste0("delta_sig_",k,"_pp")]] <- a[[paste0("sig_",k)]]-b[[paste0("sig_",k)]]
  }
  return(a)
}

aj <- function(frame,variable) {
  event <- frame[[variable]]
  last <- frame$obs_days
  competing <- frame$deaths==1 & event<1
  times <- sort(unique(c(last[competing]+1,event[event>0])))
  surv <- 1
  risk <- 0
  med <- NA_real_
  for(t in times) {
    death <- competing & (last+1==t)
    denom <- sum((event<1 | event>=t) & (last>=t | death))
    events <- sum(event==t)
    risk <- risk+surv*events/denom
    surv <- surv*(1-(sum(death)+events)/denom)
    if(is.na(med) && risk>=.5-1e-14) med <- t
  }
  return(c(risk,med))
}
primary <- read_table("primary")
if(file.exists(file.path(folder,"extension.csv"))) primary <- rbind(primary,read_table("extension"))
a <- compare(primary,"primary")
distribution <- read_table("outcome_distribution")
stopifnot(!anyDuplicated(distribution$endpoint), all(distribution$endpoint %in% names(a)))
for(i in seq_len(nrow(distribution))) {
  v <- distribution[i,]
  y <- a[[v$endpoint]]
  check(paste("distribution",v$endpoint),c(length(y),mean(y),sd(y),quantile(y,c(.025,.5,.975))),
        c(v$n,v$mean,v$sd,v$draw_p025,v$median,v$draw_p975))
}
pp <- read_table("precision")
for(i in seq_len(nrow(pp))) {
  v <- pp[i,]
  z <- if (v$batch=="pooled") a else a[a$batch==as.integer(v$batch),]
  n <- nrow(z)
  ci <- binom.test(sum(z$joint),n)$conf.int
  check(paste("batch",v$batch),c(n,sum(z$joint),mean(z$joint),ci,
    median(z$rate_ratio),median(z$excess_signal_pp),sd(z$rate_ratio)/sqrt(n),
    sd(z$excess_signal_pp)/sqrt(n)), c(v$n,v$joint_hits,v$joint_fraction,v$mc_low,v$mc_high,
      v$rate_ratio_median,v$excess_signal_pp_median,v$rate_ratio_mcse_mean,v$excess_signal_pp_mcse_mean))
}
thresholds <- read_table("thresholds")
for (i in seq_len(nrow(thresholds))) {
  row <- thresholds[i,]
  yes <- sum(a$rate_ratio<=row$limit_rr & a$excess_signal_pp<=row$limit_pp)
  check(paste("threshold",i),c(yes,binom.test(yes,nrow(a))$conf.int),c(row$hits,row$mc_low,row$mc_high))
}
for (i in 1:2) {
  persons <- read_table(paste0("incidence_batch",i))
  stopifnot(!anyDuplicated(persons[c("arm","person")]),all(persons$signal_day<=persons$obs_days),
            all(persons$first_voc_day<=persons$obs_days),all(persons$obs_days>=0))
  for(arm in c("control","primary_addon")) {
    y <- persons[persons$arm==arm,]
    z <- primary[primary$batch==i & primary$draw==0 & primary$arm==arm,]
    stopifnot(nrow(z)==1,nrow(y)==z$patients)
    risk <- aj(y[y$eligible==1,],"signal_day")
    voc <- aj(y,"first_voc_day")
    check(paste("individual risk sets",i,arm),c(100*risk[1],voc[1],voc[2]/30.4375,
      sum(y$eligible),sum(y$events),sum(y$vascular),sum(y$acs),sum(y$obs_days)/365),
      c(z$signal_risk,1-z$zero_voc,z$ttf_voc_months,z$safety_n,z$event_count,z$latent_count,
        z$acs_count,z$person_years))
  }
}
s <- compare(read_table("sensitivity"),"sensitivity")
summ <- read_table("sensitivity_summary")
changes <- read_table("paired_changes")
stopifnot(!anyDuplicated(changes[c("variant","endpoint")]),
          setequal(summ$variant,changes$variant), all(changes$endpoint %in% names(a)))
for(i in seq_len(nrow(summ))) {
  g <- summ[i,]
  z <- if(g$variant=="reference") a[a$draw < g$n/2,] else s[s$variant==g$variant,]
  b <- a[match(z$simulation_seed,a$simulation_seed),]
  stopifnot(all(z$batch==b$batch),all(z$draw==b$draw),all(z$replica==0))
  change <- changes[changes$variant==g$variant,]
  stopifnot(setequal(change$endpoint,changes$endpoint))
  for(j in seq_len(nrow(change))) {
    item <- change[j,]
    y <- z[[item$endpoint]]-b[[item$endpoint]]
    check(paste("paired change",g$variant,item$endpoint),
          c(length(y),quantile(y,c(.025,.5,.975)),mean(y),median(abs(y)),max(abs(y))),
          c(item$n,item$draw_p025,item$median_change,item$draw_p975,item$mean_change,
            item$median_abs_change,item$max_abs_change))
  }
  check(paste("matched",g$variant),c(nrow(z),sum(z$joint),median(z$rate_ratio),median(z$excess_signal_pp),
         median(z$vascular_rr),sum(z$joint & !b$joint),sum(!z$joint & b$joint)),
         c(g$n,g$joint_hits,g$rate_ratio_median,g$excess_signal_pp_median,
           g$vascular_rr_median,g$joint_gains,g$joint_losses))
}
nested <- read_table("nested_variation")
inner <- s[s$replica>0,]
nested_records <- rbind(a[a$simulation_seed %in% inner$simulation_seed,],inner)
for (k in seq_len(nrow(nested))) {
  r <- nested[k,]
  groups <- split(as.numeric(nested_records[[r$endpoint]]),nested_records$simulation_seed)
  stopifnot(all(lengths(groups)==4))
  within <- mean(sapply(groups,var))
  between <- max(0,var(sapply(groups,mean))-within/4)
  check(paste("nested",r$endpoint),c(within,between),c(r$mean_within_variance,r$between_variance))
  if(r$endpoint=="joint") {
    disagreements <- sapply(groups,function(y) mean(combn(y,2,function(v) v[1]!=v[2])))
    check("nested disagreement",c(sum(disagreements>0),mean(disagreements)),
          c(r$clusters_changing_joint,r$pairwise_joint_disagreement))
  }
}
report <- do.call(rbind,results)
write.csv(report,file.path(folder,"r_checks.csv"),row.names=FALSE)
cat(sprintf("Base R verification passed %d of %d checks. Largest discrepancy %.4g.\n",
            sum(report$pass),nrow(report),max(report$max_abs_error)))
if (!all(report$pass)) {
  print(report[!report$pass,])
  quit(status=1)
}
