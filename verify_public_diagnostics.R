#!/usr/bin/env Rscript
# Independent arithmetic using only base R. These checks use the supplied aggregate
# extractions and simulated tables. They cannot check the papers or validate biology.
args <- commandArgs(trailingOnly=TRUE)
root <- if (length(args)) args[1] else "publication"
read <- function(name) read.csv(file.path(root, paste0(name, ".csv")), stringsAsFactors=FALSE)
checks <- list()
check <- function(label, derived, stored, tolerance=1e-10) {
  stopifnot(length(derived)>0, length(derived)==length(stored))
  err <- abs(derived-stored)
  checks[[length(checks)+1]] <<- data.frame(domain=domain,check=label,n=length(err),
    max_abs_error=max(err),tolerance=tolerance,pass=all(is.finite(err)) && all(err<=tolerance))
}
index <- function(key, lookup) {
  stopifnot(!anyDuplicated(lookup))
  i <- match(key,lookup)
  stopifnot(!anyNA(i))
  i
}

domain <- "MSH"
dat <- read("inputs/msh_laboratory")
tr <- subset(dat, assessment!="baseline")
stopifnot(nrow(tr)==11, all(tr$hu_n>1), all(tr$placebo_n>1),nrow(dat)==17)
diff <- tr$hu_mean-tr$placebo_mean
half <- qnorm(.975)*sqrt(tr$hu_sd^2/tr$hu_n + tr$placebo_sd^2/tr$placebo_n)
check("Reported HU minus placebo",diff,tr$mean_difference)
check("Reported 95% limits to two decimals",c(diff-half,diff+half),c(tr$ci_low,tr$ci_high),.005001)
levels <- read("evaluation/msh_lab_levels")
contrast <- read("evaluation/msh_lab_contrasts")
traj <- read("evaluation/msh_lab_trajectory")
obs <- function(x, source=dat) {
  key <- paste(ifelse(x$visit %in% c("baseline","week10"), x$visit, "late"), x$marker)
  source[index(key,paste(source$assessment,source$marker)),]
}
modelkey <- function(x) paste(x$model,x$visit,x$marker)
stopifnot(nrow(levels)==348,nrow(contrast)==138,nrow(traj)==90,
          length(unique(levels$model))==6,!anyDuplicated(modelkey(contrast)),!anyDuplicated(modelkey(traj)))
for (arm in c("hu","placebo")) {
  a <- levels[levels$arm==arm,]
  reported <- obs(a)
  stopifnot(all(a$unit==reported$unit))
  check(paste(arm,"means"),reported[[paste0(arm,"_mean")]],a$observed)
  check(paste(arm,"SDs"),reported[[paste0(arm,"_sd")]],a$observed_sd)
  check(paste(arm,"signed errors"),a$predicted-a$observed,a$error)
  b <- subset(a,visit!="baseline")
  check(paste(arm,"nominal denominators"),obs(b)[[paste0(arm,"_n")]],b$nominal_n,0)
  base <- a[index(paste(b$model,"baseline",b$marker),modelkey(a)),]
  tolerance <- c(hb=1,anc=1,mcv=5,hbf=3)[b$marker]
  tolerance[is.na(tolerance)] <- b$observed[is.na(tolerance)]/4
  same <- (b$predicted-base$predicted)*(b$observed-base$observed)>0
  need <- b$marker=="retic" & abs(b$observed-base$observed)>=base$observed/10
  ok <- (!need | same) & abs(b$predicted-b$observed)<=tolerance
  check(paste(arm,"prespecified level rule"),as.integer(ok),as.integer(b$status=="compatible"),0)
}
align <- function(arm) {
  x <- levels[levels$arm==arm,]
  x[index(modelkey(contrast),modelkey(x)),]
}
check("Simulated difference",align("hu")$predicted-align("placebo")$predicted,contrast$predicted)
check("Reported differences in simulated table",obs(contrast)$mean_difference,contrast$observed)
check("Difference of differences in complete profiles",traj$hu_change-traj$placebo_change,traj$predicted)
early <- tr[index(paste("week10",traj$marker), paste(tr$assessment,tr$marker)),]
check("Change of published differences",obs(traj)$mean_difference-early$mean_difference,traj$observed)
arc <- subset(traj,marker=="retic")
stopifnot(nrow(arc)==18,all(arc$observed==61))
check("Opposite ARC direction across all timings and versions",sign(arc$predicted),-sign(arc$observed),0)

domain <- "Attendance"
e <- read("inputs/elipsis")
p <- (e$events_direct_pct+e$events_hospital_pct)/100
check("Reported episode care fraction",p,e$events_in_person_pct/100)
check("Reported episode partition",p+(e$events_indirect_pct+e$events_home_only_pct)/100,1)
x <- read("evaluation/attendance_pairs")
s <- read("evaluation/attendance_summary")
shifts <- read("evaluation/attendance_shifts")
id <- function(y) paste(y$batch,y$draw)
ref <- subset(x,variant=="reference")
stopifnot(nrow(x)==600, nrow(ref)==200, nrow(s)==6, nrow(shifts)==48,
          !anyDuplicated(paste(id(x),x$variant)), !anyDuplicated(paste(s$variant,s$slope)))
matched <- ref[index(id(x),id(ref)),]
check("Same seed",matched$simulation_seed,x$simulation_seed,0)
check("Same follow-up",matched$person_years,x$person_years)
check("Matched care assumptions",ifelse(x$variant=="reference",.55,p),x$care_baseline)
fix <- x$variant=="fixed_episodes"
check("Nominal intensity adjustment",x$screen_lam*ifelse(fix,p/.55,1),x$lam_ref)
check("Risk of acute chest syndrome per episode",.07*ifelse(fix,.55,x$care_baseline),x$per_episode_acs)
for (pre in c("control_","")) {
  getcol <- function(name) x[[paste0(pre,name)]]
  attend <- getcol("event_count")
  home <- getcol("home_count")
  years <- getcol("person_years")
  stopifnot(all(attend>=getcol("acs_count")),all(home>=0),all(years>0))
  check(paste0(pre,"episodes"),attend+home,getcol("latent_count"),0)
  check(paste0(pre,"rates"),c(attend,home,attend+home)/rep(years,3),
        c(getcol("rate"),getcol("home_episode_rate"),getcol("vascular_rate")))
  check(paste0(pre,"attended share"),attend/(attend+home),getcol("attended_episode_share"))
  for (field in c("latent_count","acs_count")) {
    col <- paste0(pre,field)
    check(paste(col,"in fixed-episode case"),x[[col]][fix],matched[[col]][fix],0)
  }
}
rr <- x$event_count*x$control_person_years/(x$control_event_count*x$person_years)
under <- x$latent_count*x$control_person_years/(x$control_latent_count*x$person_years)
excess <- x$signal_risk-x$control_signal_risk
check("Attended ratios",rr,x$rate_ratio)
check("Underlying ratios",under,x$vascular_rr)
check("Excess signals",excess,x$excess_signal_pp)
check("Difference in home days",x$home_pain_days_py-x$control_home_pain_days_py,x$delta_home_pain_days)
met <- rr<=.75 & excess<=5
check("Joint criterion",as.integer(met),as.integer(as.logical(x$joint)),0)
fields <- names(s)[11:22]
for (i in seq_len(nrow(s))) {
  a <- s[i,]
  sel <- x$variant==a$variant & (a$slope=="all" | x$beta_S>=0)
  label <- paste(a$variant,a$slope)
  base <- as.logical(matched$joint[sel])
  counts <- c(sum(sel),sum(rr[sel]<=.75),sum(met[sel]),sum(rr[sel]<1 & under[sel]>=1),
              sum(rr[sel]<=.75 & under[sel]>.75),sum(met[sel]&!base),sum(!met[sel]&base))
  check(paste(label,"counts"),counts,as.numeric(a[c(3,5:10)]),0)
  check(paste(label,"medians"),sapply(x[sel,fields],median),as.numeric(a[fields]))
  if (a$variant!="reference") {
    b <- shifts[shifts$variant==a$variant & shifts$slope==a$slope,]
    b <- b[index(fields,b$endpoint),]
    delta <- x[sel,fields]-matched[sel,fields]
    qq <- sapply(delta,quantile,probs=c(.025,.5,.975),type=7)
    check(paste(label,"matched shifts"),as.vector(t(qq)),c(b$draw_p025,b$median_change,b$draw_p975))
  }
}

domain <- "Band 3"
prec <- read("assay/joint_precision")
single <- read("assay/single_matrix_scale")
scale <- read("assay/response_scale")
donor <- read("assay/donor_precision")
stopifnot(nrow(prec)==1125,nrow(single)==32,nrow(scale)==16,nrow(donor)==5,
          !anyDuplicated(prec[c("enrolled","paired_sd","usability")]))
width <- function(n,sd) {
  max_variance <- n*(.10/qt(.975,n-1))^2
  pchisq(max_variance*(n-1)/sd^2,n-1)
}
check("Width conditional on evaluable count",width(donor$complete_pairs,donor$paired_sd),
      donor$probability_width_given_n)
check("Retention at planned recruitment",pbinom(donor$complete_pairs-1,donor$plan_donors,
      donor$usable_probability,lower.tail=FALSE),donor$probability_retain_n)
req <- pmax(6,ceiling(4*prec$enrolled/5))
check("Coverage threshold",req,prec$required_pairs,0)
check("Coverage probability",pbinom(req-1,prec$enrolled,prec$usability,lower.tail=FALSE),
      prec$probability_coverage)
joint <- sapply(seq_along(req),function(i) {
  n <- prec$enrolled[i]
  m <- req[i]:n
  sum(dbinom(m,n,prec$usability[i])*width(m,prec$paired_sd[i]))
})
check("Probability of both coverage and width",joint,prec$probability_coverage_and_width)
# Integrate over the sampling distribution of variance instead of using
# a noncentral t CDF. The omitted upper chi-square tail is below 1e-13.
chance <- function(n,sd,mu,margin) {
  df <- n-1
  value <- function(v) {
    z <- (mu-margin)*sqrt(n)/sd-qt(.975,df)*sqrt(v/df)
    pnorm(z)*dchisq(v,df)
  }
  integrate(value,0,qchisq(1e-13,df,lower.tail=FALSE),abs.tol=1e-12,rel.tol=1e-11)$value
}
prob <- function(signal) mapply(chance,single$evaluable,single$assumed_single_matrix_sd,
                                signal,single$margin)
check("Illustrative margin for reference response",prob(single$reference_signal),
      single$probability_lower_bound_above_margin)
check("Required mean for target assurance",prob(single$mean_required),single$probability_target)
check("Limit with complete phosphorylation blockade",1-exp(-scale$hours*scale$rate_multiplier/24),
      scale$complete_block_limit)
stopifnot(all(scale$parameter_corner<=scale$complete_block_limit+1e-10),
          all(scale$maximum<=scale$parameter_corner+1e-10))
r <- do.call(rbind,checks)
stopifnot(!anyDuplicated(r[c("domain","check")]))
write.csv(r,file.path(root,"evaluation","r_public_checks.csv"),row.names=FALSE)
print(aggregate(cbind(groups=rep(1,nrow(r)),values=r$n)~domain,data=r,FUN=sum))
if (!all(r$pass)) {
  print(subset(r,!pass))
  stop("Review the arithmetic discrepancy")
}
cat(nrow(r), "groups passed for",sum(r$n),"values. This checks arithmetic only.\n")
