// Two-component mixture for Fv/Fm: irreparable damage vs. recovery, with
// damage probability driven by the current value of the recovery trajectory
// (a joint longitudinal/hazard structure).
//
// This is an alternative to FvFm_antecedent_mixture_hazard_beta_norm.stan.
// Everything is the same (damaged component, antecedent structure, random
// effects, hazard) EXCEPT the recovery (healthy) component:
//
// --- Recovery component: lognormal on Fo/Fm = 1 - Fv/Fm ---
// The beta version rescales FvFm by a fixed asymptote (0.9), which is
// close to the single largest reading (0.892) and otherwise arbitrary. Here
// the recovery component instead models Fo/Fm = 1 - FvFm, which is
// positive with no practical upper bound, as
//     1 - FvFm ~ LogNormal(mu_rec, sigma_rec[tree_treatment]).
// Healthy readings sit near Fo/Fm =~ 0.19 (1st-99th pct 0.14-0.29), and
// the long tail of healthy readings toward low FvFm is an ordinary right
// tail on this scale. Density near FvFm = 1 shrinks smoothly (Fo/Fm -> 0),
// so no cap is needed. The change of variables y = 1 - FvFm has unit
// Jacobian, so lognormal_lpdf(1 - FvFm | ...) is already a density for FvFm.
//
// --- Shifted lognormal: fixed lower bound delta_rec on Fo/Fm ---
// Healthy Fo/Fm has essentially no readings below ~0.12, and log(Fo/Fm) is
// right-skewed (skewness ~0.44 for readings with FvFm > 0.7), so a plain
// lognormal is too light in the low-FvFm shoulder. Shifting by delta_rec,
//     1 - FvFm - delta_rec ~ LogNormal(mu_rec, sigma_rec[tree_treatment]),
// makes the log scale close to symmetric at delta_rec ~ 0.1. delta_rec is
// passed in as data (fixed, not estimated): estimating it would pile the
// posterior against the smallest observed Fo/Fm (0.108, a single reading).
// It also caps the recovery component at FvFm < 1 - delta_rec; every
// observed reading must sit below that cap (checked in transformed data).
// With the shift, mu_rec is log(Fo/Fm - delta_rec), so beta[1] is the
// healthy baseline of that quantity, not of log(Fo/Fm) itself.
//
// --- Sign convention: higher mu_rec means WORSE ---
// mu_rec is log(Fo/Fm), so stress raises it. beta/alpha therefore have the
// opposite sign from the beta version (positive = lower FvFm), and the
// depression below the healthy baseline is d = mu_rec - beta[1].
//
// As in the beta version: FvFm <= 0 gets all of its mixture mass from the
// damaged component (uniform severity + normal noise, full support); the
// recovery-component dispersion varies by tree_treatment; there is a
// measurement-day random effect in mu_rec that is removed from the
// depression d, so a transiently low day does not raise P(damaged).

functions {

  // Density of y = s + e, with s ~ Uniform(0, u) and e ~ Normal(0, sigma):
  // (Phi(y / sigma) - Phi((y - u) / sigma)) / u
  // Readings above u / 2 use the equivalent upper-tail difference, since both
  // lower-tail log CDFs round to 0 when y is far above u and sigma is small.
  real uniform_noise_lpdf(real y, real u, real sigma) {
    real z_hi = y / sigma;
    real z_lo = (y - u) / sigma;
    real log_diff = (y > u / 2)
        ? log_diff_exp(std_normal_lcdf(-z_lo | ), std_normal_lcdf(-z_hi | ))
        : log_diff_exp(std_normal_lcdf(z_hi | ), std_normal_lcdf(z_lo | ));
    return log_diff - log(u);
  }

}

data {

  int<lower=1> Ndays;                // number days for which the mean can be calculated (Ndays_total - Nlag)
  int<lower=1> Ntrees;               // Number of trees in data
  int<lower=1> Nlag;                 // number of lag days included in the antecedent window
  int<lower=1> N;                    // total number of rows in the data
  int<lower=1> K;                    // columns in the mean design matrix. Intercept must be column 1
  int<lower=1> Npanels;              // Number of unique panels/branches tracked
  int<lower=1> Ntree_trt;            // number of tree_treatment levels (recovery dispersion varies by this)
  int<lower=1> Ngroups;              // number of tree_treatment x heat_treatment groups (alpha1 varies by this)

  // Fv/Fm on the raw scale (can legitimately be <= 0). The recovery
  // component models 1 - FvFm (= Fo/Fm); the damaged component models FvFm.
  vector[N] FvFm;                                   // placeholder (e.g. -99) where missing
  array[N] int<lower=0, upper=1> pa_FvFm;           // presence/absence of Fv/Fm measurement
  array[N] int<lower=1, upper=Ndays> date_index;    // date index lookup

  // --- lagged environmental variables --- //
  matrix[Ndays, Nlag] Tmax;
  matrix[Ndays, Nlag] VAP;
  matrix[Ndays, Nlag] wind;
  matrix[Ndays, Nlag] rad;
  

  // --- Experimental design  --- //
  matrix[N, K] X;                                   // design matrix for the recovery-component mean
  array[N] int<lower=1, upper=Ntrees> tree_id;      // index lookup for the tree random effect
  array[N] int<lower=1, upper=Npanels> panel_id;    // index lookup for the panel random effect
  array[N] int<lower=1, upper=Ntree_trt> tree_trt_id;  // index lookup for the tree_treatment-specific dispersion
  array[N] int<lower=1, upper=Ngroups> group_id;    // index lookup for the group-specific antecedent Tmax slope
  int<lower=1> Nmdays;                              // number of distinct days with an FvFm measurement
  array[N] int<lower=1, upper=Nmdays> mday_id;      // index lookup for the measurement-day random effect

  real<lower=0, upper=1> delta_rec;                 // fixed shift: lower bound on Fo/Fm in the recovery component

}

transformed data {

  // A reading at or above the recovery cap (FvFm >= 1 - delta_rec) would get
  // zero likelihood from both components, so refuse to fit in that case.
  for (n in 1:N) {
    if (pa_FvFm[n] && FvFm[n] >= 1 - delta_rec)
      reject("delta_rec = ", delta_rec, " caps the recovery component at FvFm < ",
             1 - delta_rec, ", but row ", n, " has FvFm = ", FvFm[n]);
  }

}

parameters {

  // --- recovery component mean, with the antecedent (SAM) structure

  vector[K] beta;                       // regression coefficients: intercept, plus design covariates
  vector[Ngroups] alpha1;               // antecedent Tmax coefficient, varies by tree x heat treatment group
  vector[3] alpha_rest;                 // antecedent coefficients for VAP, wind, radiation (shared across groups)
  vector<lower=0>[Ntree_trt] sigma_rec; // recovery-component log-scale SD of Fo/Fm, by tree_treatment
  vector[Ntrees] u_tree_std;            // non-scaled tree random effects
  vector[Npanels] u_panel_std;          // non-scaled panel effects
  vector[Nmdays] u_day_std;             // non-scaled measurement-day effects
  real<lower=0> sigma_tree;             // sd for tree effects
  real<lower=0> sigma_panel;            // sd for panel effects
  real<lower=0> sigma_day;              // sd for measurement-day effects

  simplex[Nlag] w;                      // lag weights, freely estimated (see header note)

  // --- damaged component --- //
  real<lower=0> sigma_dmg;              // measurement-noise SD of damaged readings, on the FvFm scale
  real<lower=0, upper=0.5> U_dmg;

  // --- tipping/hazard model: P(damaged) as a function of how far mu_rec
  // has fallen below the healthy baseline --- //
  real kappa0;                          // logit intercept at zero depression
  real<lower=0> kappa1;                 // slope on depression below baseline; >0 since more depressed must mean more likely damaged

}

transformed parameters {

  // --- Construct cumulative effect ---
  vector[Ndays] ant_Tmax = Tmax * w;
  vector[Ndays] ant_VAP = VAP * w;
  vector[Ndays] ant_wind = wind * w;
  vector[Ndays] ant_rad = rad * w;

  vector[N] mu_rec;    // log-scale location of Fo/Fm (= 1 - FvFm) in the recovery component; higher = worse
  vector[N] eta;       // logit of P(damaged)

  for (n in 1:N) {
    mu_rec[n] = X[n, ] * beta
        + alpha1[group_id[n]] * ant_Tmax[date_index[n]]
        + alpha_rest[1] * ant_VAP[date_index[n]]
        + alpha_rest[2] * ant_wind[date_index[n]]
        + alpha_rest[3] * ant_rad[date_index[n]]
        + u_tree_std[tree_id[n]] * sigma_tree
        + u_panel_std[panel_id[n]] * sigma_panel
        + u_day_std[mday_id[n]] * sigma_day;

    // Depression below the healthy baseline: how far log(Fo/Fm) has risen
    // above beta[1], the healthy intercept. fmax(.,0) means nothing happens until
    // the fitted trajectory actually sinks below baseline -- the tipping
    // point -- after which the odds of damage rise with depression. This
    // responds to depression from ANY source (antecedent weather, needle
    // age, panel idiosyncrasies, ...): a branch that is already running low
    // for whatever reason is closer to collapse -- except the
    // measurement-day effect, which is removed here (see header note).
    real d_n = (mu_rec[n] - u_day_std[mday_id[n]] * sigma_day) - beta[1];
    eta[n] = kappa0 + kappa1 * fmax(0.0, d_n);
  }

}

model {

  // --- priors: recovery-component location / antecedent structure ---
  // Intercept is the healthy baseline of log(Fo/Fm - delta_rec), with
  // healthy Fo/Fm =~ 0.19: log(0.09) =~ -2.4 at delta_rec = 0.1, up to
  // log(0.19) =~ -1.66 at delta_rec = 0. This prior covers that whole range.
  beta[1] ~ normal(-2, 1);
  beta[2:K] ~ normal(0, 1);
  // alpha1 (Tmax) is a vector[Ngroups] (expected Ngroups = 4: tree_treatment
  // x heat_treatment); kept at the same tight sd = 0.5 as alpha_rest since
  // independent per-group slopes have more freedom to trade off against
  // each other than a single shared scalar did, and an earlier fully
  // group-specific alpha vector showed mixing problems on its own.
  alpha1 ~ normal(0, 0.5);
  alpha_rest ~ normal(0, 0.5);
  // Healthy Fo/Fm spans roughly 0.14-0.29: a log-scale SD of ~0.2 with no
  // shift, ~0.35 at delta_rec = 0.1.
  sigma_rec ~ normal(0, 0.5);
  u_tree_std ~ std_normal();
  u_panel_std ~ std_normal();
  sigma_tree ~ student_t(10, 0, 1);
  sigma_panel ~ student_t(10, 0, 1);
  u_day_std ~ std_normal();
  sigma_day ~ student_t(10, 0, 1);

  w ~ dirichlet(rep_vector(1, Nlag));

  // --- priors: damaged component ---
  // sigma_dmg is now instrument noise only, not the spread of damage severity:
  // the lowest readings reach about -0.1, and a pooled fit gives ~0.055.
  sigma_dmg ~ normal(0, 0.1);
  U_dmg ~ normal(0.4, 0.1);

  // --- priors: tipping/hazard model ---
  // (95 + 43 restored rows) / (3870 + 43 total) =~ 3.5% base rate =>
  // logit(0.035) =~ -3.3 at zero depression.
  kappa0 ~ normal(-3, 1.5);
  // Healthy/damaged separation is ~1.5 units of log(Fo/Fm) with no shift
  // (0.19 vs. ~0.86 for a typical damaged reading of FvFm =~ 0.14), ~2.1
  // units of log(Fo/Fm - 0.1) at delta_rec = 0.1; wanting P(damaged)
  // noticeably elevated (~0.3) by d =~ 1.6 implies kappa1 =~ 1.5, well
  // inside this prior.
  kappa1 ~ normal(0, 2);
  // u_panel_p_std ~ std_normal();
  // sigma_panel_p ~ student_t(10, 0, 0.5);

  // --- likelihood ---
  // FvFm ~ pi * (Uniform(0, U_dmg) + Normal(0, sigma_dmg))
  //        + (1 - pi) * [1 - LogNormal(mu_rec, sigma_rec)],  logit(pi) = eta.
  // The recovery term is restricted to 0 < FvFm < 1 - delta_rec: FvFm <= 0
  // gets all its mixture mass from the damaged component, as in the beta
  // version, and 1 - FvFm - delta_rec must be positive for the lognormal.
  for (n in 1:N) {
    if (pa_FvFm[n]) {
      real lp_d = log_inv_logit(eta[n]) + uniform_noise_lpdf(FvFm[n] | U_dmg, sigma_dmg);
      real lp_r = (FvFm[n] > 0 && FvFm[n] < 1 - delta_rec)
          ? log1m_inv_logit(eta[n]) + lognormal_lpdf(1 - FvFm[n] - delta_rec | mu_rec[n], sigma_rec[tree_trt_id[n]])
          : negative_infinity();
      target += log_sum_exp(lp_d, lp_r);
    }
  }

}

generated quantities {
  vector[N] pi_dmg;        // covariate-driven P(damaged), i.e. inv_logit(eta)
  vector[N] p_dmg;         // posterior responsibility P(damaged | Fv) -- the classifier
  vector[N] log_lik;       // per-row mixture log-density, 0 where unobserved; for loo
  vector[N] FvFm_rep;      // posterior-predictive replicate for raw Fv

  for (n in 1:N) {
    real lp_d = log_inv_logit(eta[n]) + uniform_noise_lpdf(FvFm[n] | U_dmg, sigma_dmg);
    real lp_r = (FvFm[n] > 0 && FvFm[n] < 1 - delta_rec)
        ? log1m_inv_logit(eta[n]) + lognormal_lpdf(1 - FvFm[n] - delta_rec | mu_rec[n], sigma_rec[tree_trt_id[n]])
        : negative_infinity();

    pi_dmg[n] = inv_logit(eta[n]);

    // pi_dmg uses the fitted trajectory only; p_dmg additionally conditions
    // on the observed value. Both are wanted -- the gap between them is
    // where the depression-based hazard fails to anticipate damage that
    // actually happened.
    log_lik[n] = pa_FvFm[n] ? log_sum_exp(lp_d, lp_r) : 0;
    p_dmg[n] = pa_FvFm[n] ? exp(lp_d - log_sum_exp(lp_d, lp_r)) : pi_dmg[n];

    FvFm_rep[n] = bernoulli_rng(pi_dmg[n])
                    ? uniform_rng(0, U_dmg) + normal_rng(0, sigma_dmg)
                    : 1 - (delta_rec + lognormal_rng(mu_rec[n], sigma_rec[tree_trt_id[n]]));
  }

}
