# Mathematical model and solver contract

Status: target specification. The bundled reference prototype implements a deliberately smaller fixed-dictionary subset; the capability inventory and implementation plan determine which parts are already executable.

This document defines an explicit generative family and a staged inference procedure. It specifies proposed engineering choices. The historical foundations and their limits are documented in [01_scientific_basis.md](01_scientific_basis.md).

## 1. Observation contract and units

Use the following internal conventions consistently:

| Symbol | Shape or type | Meaning and units |
| --- | --- | --- |
| \(Y\) | \(T\times C\) | Calibrated measured voltage, microvolts. |
| \(t_n\) | \(T\) | Sample time in seconds within a recording segment. |
| \(M\) | \(T\times C\), Boolean | Valid-observation mask; false for missing, saturated, or excluded samples. |
| \(r_c^0\) | \(C\times 3\) | Nominal contact coordinates, micrometres, in a declared reference frame. |
| \(g(c)\) | \(C\), integer | Mechanically coherent channel group. |
| \(z_c(t)\) | three-vector | Effective contact sampling coordinate relative to the chosen tissue/field frame, micrometres. |
| \(i\) | integer | A latent unit index, not an anatomical cell identity. |
| \(e\) | event record | Unit, segment, integer sample, fractional sample offset, amplitude, and quality fields. |
| \(\tau_e\) | scalar | Continuous event time in seconds. |
| \(a_e\) | positive scalar for an active event | Canonical `amplitude_rel`; dimensionless. |
| \(b_i\) | positive scalar per unit/template version | Canonical `baseline_amplitude_uv`; microvolts under the recorded reference-grid norm. |
| \(S_i\) | position × lag × state → scalar | Dimensionless shape; its baseline shape has unit L2 norm on a fixed reference grid. |
| \(F_i\) | position × lag × state → scalar | Unit voltage field, microvolts. |
| \(B\) | \(T\times C\) | Restricted background model, microvolts. |
| \(\sigma_c\) | \(C\), positive | Noise scale, microvolts, with a declared estimator and floor. |

Keep raw integer ADC counts and conversion metadata available. Conversion to microvolts is applied once. If a reader has already applied gain or offset, record that fact and do not scale again.

**Production-v2 amplitude contract, required in P0-02.** The canonical event field is `amplitude_rel`; the corresponding unit/template version stores `baseline_amplitude_uv`. Both are finite and strictly positive for an active assigned event. The run declares `amplitude_convention: relative_to_unit_baseline`. `amplitude_uv` is a legacy reference field and must be rejected as a production event amplitude, even if an artifact already has `schema_version: 2` and segment-local indices. An unresolved/null hypothesis has no active unit-amplitude pair; an inactive event is not represented as a positive event with an epsilon substituted for zero.

Factor the existing voltage-valued field as

\[
F_i(r,\ell,h)=b_i S_i(r,\ell,h),\qquad
\sum_{(c,m)\in Q_i}S_i(r_c^{\rm ref},\ell_m,h_0)^2=1.
\tag{1a}
\]

Here \(Q_i\) is an immutable, versioned reference channel/lag grid in the unwhitened measured-voltage domain; \(h_0\) and the reference geometry are declared. The norm is a discrete sum on that grid, not a time integral or a norm that changes with each event's observation mask. Shape polarity remains in \(S_i\); \(b_i\) is positive. Consequently `baseline_amplitude_uv` is the voltage L2 scale on this declared grid, **not automatically a peak or peak-to-peak voltage**, and it is not sampling-rate independent. Changing the grid, channel support, reference domain or normalization requires a new gauge/template version and an explicit conversion. Spatial whitening and AR filtering do not redefine this amplitude scale.

The production shape payload stores dimensionless shape coefficients plus \(b_i\), or exposes a derived voltage field \(F_i\) whose coefficients already contain \(b_i\). These are equivalent representations of one parameterization, not independent free scales. Equation (1) multiplies \(a_eF_i\); an implementation rendering \(a_eb_iS_i\) must not multiply by the baseline again. Every unit records `amplitude_gauge_id: unit_l2_reference_grid_median_log_v1`, `reference_grid_id`, `template_version`, its calibration support/eligibility rule, and whether its baseline is estimated or a declared reference used because calibration support is insufficient.

**Reference-to-target amplitude conversion.** The bundled v1 reference uses a dimensionless unit-L2 template \(T_i\) and event `amplitude_uv` \(A_e\). A full production migration must load the matching template bank and source provenance, verify the original normalization/domain, select a declared positive baseline \(b_i\), and set \(S_i=T_i\), \(F_i=b_iT_i\), and `amplitude_rel` \(=A_e/b_i\). Thus \(A_eT_i=(A_e/b_i)(b_iT_i)\) exactly when the same frozen waveform/observation representation is used. Do not copy the numeric value of `amplitude_uv` into `amplitude_rel`. For example, a 30 µV legacy coefficient and a 20 µV baseline imply `amplitude_rel=1.5`; using 30 as the relative value would over-scale that event by a factor of 20.

Exact amplitude/coordinate reparameterization does not make conversion from the legacy linear interpolation family to C2 spline coefficients exact for every fractional shift. That is a separate representation conversion: declare its coefficient fit and test its voltage/timing error over the required phases/support. Test scaling equivalence first within one fixed renderer, then test representation-conversion error separately.

The coordinate-only `legacy_v1` helper intentionally retains `amplitude_uv` and labels its output `migration_scope: reference_v1_fixture_only`. It is not a production-v2 result and cannot complete P0-02. Production promotion requires both the time and amplitude contracts. A zero legacy coefficient must trigger an explicit inactive-event exclusion with source-row provenance, or a clear rejection if no exclusion policy was selected; it must never be clipped to epsilon to enter a log prior. Keep the original artifact unchanged. Priors, bounds and densities also need the declared change of variables; voltage equality alone does not establish equality of penalized objectives or posterior measures.

The production schema v2 stores an event’s time coordinates as `(segment_id, sample_index, fractional_offset)`, where `sample_index` is segment-local and the offset is in \([-0.5,0.5)\). For a regular segment,

\[
\tau_e=t_{0,s}+(n_e+\delta_e)/f_s.
\]

The physical event time is not the index into a globally concatenated trace. Segment gaps, resets, dropped samples, and explicit acquisition timestamps must survive ingestion. Never interpolate a waveform across a recording discontinuity. A segment with genuinely irregular sample times requires an explicit evaluation path or a declared, documented resampling step; an ordinary sample-rate-only convolution is insufficient.

In this equation, `n_e` is always segment-local, with `0 <= n_e < segment_length[segment_id]`; the continuous center must also lie in its recorded segment. Native reference schema v1 stores a storage-global `sample_index`. Only the isolated, explicitly versioned legacy adapter may use that convention: derive `n_e = v1_sample_index - segment_start[segment_id]`, validate bounds, and preserve `fractional_offset` and the acquisition-clock time. No production renderer or reader may guess the index convention from its numeric value. Preserve a storage offset as separate provenance when useful. See `11_configuration_and_results.md` for migration and round-trip requirements.

## 2. Forward equation

Define the noiseless signal before any optional analysis transform:

\[
X_{nc}=B_c(t_n)+A_c(t_n)+
\sum_{e\in\mathcal E}a_e
F_{i_e}\!\left(z_c(t_n),t_n-\tau_e,h_e;\theta_{i_e}\right).
\tag{1}
\]

Here \(A\) contains explicitly modeled artifacts or external nuisance regressors, if enabled. A disabled artifact model means artifact intervals are masked; it does not mean all unexplained transients should become neurons. \(h_e\) is a constrained waveform state, such as a function of preceding interspike interval. Event support is finite and declared. Summing events handles overlaps directly.

The observation equation is

\[
Y=\mathcal H[X]+\epsilon.
\tag{2}
\]

\(\mathcal H\) includes any fixed acquisition response represented explicitly by the model. In the first implementation, templates are defined in the measured-voltage domain and \(\mathcal H=I\); they already contain the acquisition filter's effect. Do not apply a second acquisition filter to such templates.

If the sorting path applies a known linear transform \(P\), such as a fixed reference transform, high-pass filter, or whitening operator, its objective compares \(P[Y]\) with \(P[\mathcal H[X]]\). Apply the same transform and boundary convention to both. The result is a reconstruction of transformed voltage. Claim reconstruction of broadband raw voltage only when the unfiltered model and its background branch actually support that check.

For slow movement, evaluating geometry at \(\tau_e\) throughout an event can accelerate (1). This approximation is allowed only with an explicit bound or measured comparison showing that within-waveform movement is negligible at the selected accuracy. Abrupt movement or artifacts do not meet that assumption automatically.

## 3. Forward-family levels

### 3.1 Fixed per-channel waveforms: the zero-pretraining starting point

For each unit, fit a finite waveform \(W_{ic}(\ell)\) on each relevant contact. Define

\[
F_i(z_c^0,\ell;\theta_i)=W_{ic}(\ell).
\tag{3}
\]

**Required P0-03 renderer.** Represent the temporal waveform with a uniform, compact cubic B-spline basis, evaluated in PyTorch CPU float64 before acceleration:

\[
W_{ic}(\ell)=\sum_q\theta_{icq}\,
\beta_3(\ell/\Delta-q),\qquad
\beta_3(x)=
\begin{cases}
(4-6x^2+3|x|^3)/6,& |x|<1,\\
(2-|x|)^3/6,&1\le |x|<2,\\
0,&|x|\ge2.
\end{cases}
\tag{3a}
\]

The proposed initial knot spacing is \(\Delta=1/f_s\) seconds. The \(\theta\)'s are voltage-valued spline coefficients, not raw sampled template values; derive them by a declared fit when importing a sampled waveform. Under (1a), they equal `baseline_amplitude_uv` times the dimensionless shape coefficients. They are a derived/cache representation of that single scale, not a second freely normalized template. The same convention applies to the restricted-field coefficients in (4). Finite coefficient support extends by two knot spacings on either side. Use the complete compact basis support and its zero extension so the waveform, first derivative, and second derivative are continuous at both knots and the outer boundary. Do not truncate a nonzero spline at the old snippet edge or use repeated interior knots that reduce continuity. Template-center and waveform/amplitude gauges still apply. The mathematical representation follows the spline conventions in [S13]; this exact renderer choice is proposed and not yet implemented.

The existing NumPy v1 piecewise linear renderer remains a **compatibility oracle only**. Linear interpolation has valid first derivatives almost everywhere; within an interpolation interval its waveform curvature is zero and at slope-changing knots it lacks a continuous first derivative. An autodiff engine can differentiate its branches, but that does not supply the smooth curvature needed for the planned timing/Hessian diagnostics. Do not claim that linear interpolation is inherently impossible to differentiate. Keep v1 outputs unchanged. Validate the new renderer against independent cubic-basis evaluations and finite differences; compare old and new waveforms only under an explicit coefficient-conversion and approximation tolerance. Fractional-time equality to v1 is not a requirement for a deliberately different interpolation family.

Equation (3) does not identify a continuous spatial field away from the observed contacts. It is the default for four-contact tetrodes when physical contact geometry is unknown or underdetermined. It can still model overlapping spikes, burst amplitude changes, timing uncertainty, and per-recording waveform discovery.

A supplied waveform dictionary is useful for numerical verification. It is not a complete spike sorter until the dictionary is inferred from the recording without access to ground truth.

### 3.2 Restricted continuous field for known geometry

For spatial experiments, use a small, smooth field basis anchored in the nominal coordinate system:

\[
F_i(r,\ell;\theta_i)=
\sum_{p=1}^{P_i}\sum_{q=1}^{Q_i}
\theta_{ipq}\,\phi_{ip}(r)\,\psi_q(\ell).
\tag{4}
\]

The spatial basis may be compact radial basis functions or a local spline on known contact positions; the temporal basis is a spline or low-rank basis. Basis locations and spatial length scales are fixed or independently constrained in the first geometry experiment. Fit only supported local fields; exclude far extrapolation or mark it unsupported.

Do not introduce a free neuronal position parameter if translating the basis centers can produce the same field. Such a redundant coordinate creates another gauge. An empirical field's center is not necessarily the soma location.

A low-rank factorization of \(\theta\) is an optimization convenience. Its rotations and scale must be fixed by an explicit normalization or handled as redundant parameters. Prefer a direct coefficient matrix at small scale; premature factorization complicates identifiability checks.

### 3.3 Burst and waveform-state extension

Initially allow event amplitude variation with a shrinkage prior. Add waveform shape variation only after the fixed-shape model has been evaluated:

\[
F_i(r,\ell,h_e)=F_{i0}(r,\ell)
 +\sum_{k=1}^{K_h}\beta_{ek}F_{ik}(r,\ell).
\tag{5}
\]

Use a small \(K_h\), a prior tying \(\beta_e\) to interpretable history features, and a residual component orthogonal to the amplitude direction. A free high-dimensional waveform for every event would defeat unit identity and can fit noise. Bounds or shrinkage are therefore part of the model, not an optional optimization detail.

History features depend on the current event assignment. Recompute them for every candidate joint assignment, including the sorted union of event trains in a proposed merge, and again after accepted topology changes. A history state learned from two already-split burst clusters is not a valid test of the merged hypothesis. Reset history at acquisition gaps and record any unobserved prehistory. P2-07 therefore supplies same-group merge proposals before P2-02 finalizes burst physiology; P2-02 and P2-03 subsequently alternate to a finite joint stability criterion. Do not pass synthetic truth or a comparator's ground-truth alignment into this step.

### 3.4 Biophysical extension

A later compartment model can replace (4): sum compartment current contributions through a specified volume conductor and contact integration operator. Explicitly document current units, conductivity units, coordinate conversion to metres, reference, and front-end response. Test its numerical outputs against an independent simulator such as LFPy [S06].

A trained neural field is a separate model version. It is not required for amortized initialization and should not silently replace (3) or (4).

## 4. Mechanics and temporal motion are different priors

### 4.1 Geometry parameterization

For each mechanically coherent group \(g\), write

\[
z_c(t)=R_g(t)\big[r_c^0+D_c q_g(t)\big]+u_g(t),
\qquad c\in g.
\tag{6}
\]

\(R_g\) is an optional proper rotation; \(u_g\) is relative translation; \(D_c q_g\) is a small allowed deformation. Default rotations to identity. For a known shank, begin with a single allowed translation axis and a small set of smooth control points. For a tetrode, default to fixed geometry until separate evidence supports a deformation mode.

Coordinates in (6) are relative sampling locations. A change could represent probe motion, tissue motion, or another effect the model expresses as relative motion. Name outputs `relative_displacement_um` unless independent measurements justify a physical attribution.

Anchor the frame at a declared reference time or calibration interval. In the simplest experiment, set \(u_g(t_0)=0\), \(R_g(t_0)=I\), and \(q_g(t_0)=0\), taking \(r_c^0\) as the effective initial layout. If calibration provides a different reference, record it explicitly.

### 4.2 Graph stiffness

Let \(G_g\) be an oriented edge-incidence matrix on contacts within group \(g\), and let \(k_{ab}\ge 0\) weight each mechanical connection. For small body-frame deformation \(d_g\), define

\[
K_g=\big[G_g^\mathsf T\operatorname{diag}(k)G_g\big]\otimes I_3,
\qquad
\mathcal R_{\rm mech}=\frac12\sum_j w_j
d_g(t_j)^\mathsf T K_gd_g(t_j).
\tag{7}
\]

For multiple uncoupled groups, \(K_{\rm mech}=\operatorname{blockdiag}(K_1,\ldots,K_G)\). Do not add edges between separate tetrodes merely to improve conditioning. Add common support or shaft couplings only when mechanically justified and represented in the metadata.

This mechanical graph is separate from the statistical innovation covariance in Section 5 and from the joint inference neighborhoods in Section 8. Mechanical independence does not imply statistical noise independence. A cross-group shared-neuron proposal or an eight-channel joint fit must leave the immutable acquisition groups and the supplied mechanical graph unchanged.

This graph term penalizes differential displacement. It has a translation null space. A direct vector-spring penalty on world-coordinate displacements is also not invariant to rigid rotation; (6) separates pose from body deformation so that the intended roles remain clear. Remove rigid translation and, when rotations are enabled, rotational modes from the deformation basis \(D\) to prevent duplicate representations.

There are two legitimate interpretations of \(K\):

1. **Statistical precision:** with positions in micrometres, \(K\) has inverse-square-micrometre units after normalization. The quadratic is a dimensionless negative-log prior.
2. **Measured physical stiffness:** with displacements in metres and stiffness in newtons/metre, the quadratic is energy. Divide by an explicitly justified energy scale before adding it to a statistical objective.

Do not call an arbitrary numeric regularization weight a measured mechanical stiffness. The prior can stabilize optimization without establishing physical contact positions.

### 4.3 Temporal smoothness

Use independent control-point splines for \(u_g(t)\) and \(q_g(t)\). Penalize temporal derivatives, for example

\[
\mathcal R_{\rm time}=\frac{\lambda_v}{2}\int\!\|\dot u_g(t)\|^2dt
 +\frac{\lambda_a}{2}\int\!\|\ddot u_g(t)\|^2dt
 +\frac{\lambda_q}{2}\int\!\|\dot q_g(t)\|^2dt.
\tag{8}
\]

Choose coefficients with stated units or nondimensionalize time and position first. Discretization must account for knot spacing. Changing the chunk size or control-point spacing must not silently change the intended prior strength. Mechanical coupling across contacts does not itself enforce smoothness through time.

Step motion requires a separate change-point model or declared breaks in the smoothness prior. Do not stretch a smooth spline through an acquisition gap and call the result observed motion.

## 5. Likelihood and masking

### 5.1 Staged diagonal baseline

P0/P1 may use fixed diagonal noise estimates as an explicitly limited baseline:

\[
\mathcal L_{\rm obs}=\frac12\sum_{n,c:M_{nc}=1}
\left[\frac{(Y_{nc}-\widehat Y_{nc})^2}{\sigma_c^2}
 +2\log\sigma_c\right].
\tag{9}
\]

Estimate \(\sigma_c\) on a declared robust background sample and freeze it within an optimization stage. Put a positive floor on it. If the noise is updated later, include its normalization term, use a restricted update, and report the change. Allowing noise variance to grow arbitrarily can make bad reconstructions look adequate.

For a purely instantaneous covariance \(\Sigma\), use the observed-channel submatrix at each sample. If \(O_n\) is the observed channel set,

\[
\mathcal L_n=\tfrac12 r_{n,O_n}^\mathsf T
\Sigma_{O_nO_n}^{-1}r_{n,O_n}
 +\tfrac12\log\det\Sigma_{O_nO_n}.
\tag{10}
\]

Masking after dense whitening is not generally equivalent to (10). Missing channels must not leak into valid whitened samples. The same issue arises with temporal filtering near gaps: expand invalid intervals by the filter support or process segments independently with recorded boundary handling.

### 5.2 Required P2-05 colored-noise model

P2 introduces a conditional Gaussian innovation likelihood with low-order AR(\(p\)) temporal structure. Let \(P_{\rm fit}\) be the complete fixed observation/preprocessing operator, including any reduction of an exact reference null space to independent fitting coordinates, and let \(r=P_{\rm fit}[Y]-P_{\rm fit}[\widehat Y]\). Index its fitting coordinates by \(k\). When no coordinate reduction is required, \(k\) may be the original channel index and these are per-channel AR models. After reduction, AR coefficients belong to the independent fitting coordinates, not to the physical contacts. Define

\[
r_{nk}=\sum_{j=1}^{p_k}\phi_{kj}r_{n-j,k}+u_{nk},
\quad
(D_\phi r)_{nk}=u_{nk},
\quad
u_n\sim\mathcal N(0,\Omega).
\tag{10a}
\]

\(\Omega\) is the instantaneous covariance of the innovations in the declared fitting coordinates, in squared microvolts for a dimensionless coordinate transform. It is not a mechanical stiffness matrix, a neuron-sharing graph, or a substitute for \(D_\phi\). The proposed first configuration uses order 4 on each fitting coordinate; a frozen development comparison may select from \(p_k\in\{0,1,2,4,8\}\), with a common maximum-lag hold-back for comparable objectives. These are engineering defaults, not established physiological constants. No autoregressive coefficient is fitted using held-out test samples or labels.

Fit the AR coefficients robustly on training/development background samples after excluding detected spike neighborhoods, known artifacts, saturation, and all their transform/history support. Use bounded robust weights, a declared ridge floor, and stable reduction order. Every lag used by a fitted regression row must be observed and belong to the same uninterrupted interval. A missed spike can still contaminate that background; record the exclusion policy and check the fitted innovations. Initial estimates may be refined from training residuals in a new, recorded noise-model stage, with candidate histories/exclusions frozen within each comparison. Freeze coefficients and covariance during an event/model comparison so that a worse event explanation cannot inflate its own noise model.

Constrain each AR polynomial \(1-\sum_j\phi_{kj}z^j\) to have its roots outside the unit circle, with a recorded numerical margin. Near-unit or unstable fits must be rejected or replaced by a declared lower-order model selected on development data; do not silently clip unstable coefficients after fitting. A finite AR order can approximate some colored noise but cannot represent every cross-lag dependence. Failure of the residual diagnostics below limits the likelihood's interpretation.

The operator order is fixed: **physical-coordinate observation/prediction, complete fixed observation transform including independent fitting-coordinate reduction, coordinate-specific AR innovation filter, then instantaneous spatial whitening**. Reduce an exact common-reference null space before fitting or applying unequal AR filters: filtering physical referenced channels first can change the fixed reference subspace and is a different model requiring a separate derivation. Freeze and record the coordinate map; do not change it silently between hypotheses or mask patterns. In the usual signal-filter notation the innovation filter has numerator `[1, -phi_1, ..., -phi_p]` and denominator `[1]`, rather than the inverse AR synthesis filter [S14]. Apply the composed operator identically to observations and the total prediction, with identical support, state, and masks. Coordinate-specific temporal filters generally do not commute with dense spatial whitening.

### 5.3 Initial states, gaps, and missing observations

The first P2 implementation uses a deliberately conservative **segmented conditional likelihood**, not an exact stationary likelihood over all recorded samples. Propagate source masks through the complete fixed observation/filter/coordinate operator before forming maximal runs within each gap-free source segment. Each run has a fixed observed fitting-coordinate set \(O_b\); when coordinates are physical channels, this is the observed-channel set. Empty observed sets contribute no likelihood and are reported as excluded. Any acquisition gap or resulting observation-mask-set transition resets the statistical domain; no coordinate's filter state survives a mask interruption. A mixed coordinate is unavailable if any required source observation is unavailable. Do not fill missing physical channels to retain a reduced coordinate.

In each run, condition on its first \(h\) observed residual vectors, where \(h\ge\max_k p_k\). Use the same frozen \(h\), run partition, and scored samples for all order/hypothesis comparisons. The baseline uses \(h=8\) for the stated order grid. Those initial samples provide actual history but do not contribute a likelihood term. They are reported as burn-in/conditional-prefix samples, not fabricated zeros or fully scored observations. Runs with no remaining scored samples return insufficient support. A computational zero-state initialization is permitted only if every affected prefix output is excluded and later outputs equal evaluation from the actual observed lag values. Chunk boundaries inside a continuous run must carry the real history or a sufficient halo; they must not create additional resets or change the scored set.

For each retained innovation vector use the marginal covariance on its fixed observed set:

\[
\mathcal L_{\rm AR}
=\frac12\sum_b\sum_{n\in I_b^{\rm scored}}
\left[u_{n,O_b}^{\mathsf T}\Omega_{O_bO_b}^{-1}u_{n,O_b}
 +\log\det\Omega_{O_bO_b}+|O_b|\log(2\pi)\right].
\tag{10b}
\]

Use a Cholesky solve, not an explicit matrix inverse. The precision of an observed marginal is generally not the corresponding submatrix of the full precision. Never concatenate samples across a mask hole, run a filter through NaNs/zeros, or whiten the full vector and mask afterwards. More permissive per-coordinate reset schedules require a separately derived likelihood with demonstrated conditioning/missingness semantics; they are not an undocumented speed optimization of (10b).

Conditional on the retained prefix, the unit-leading-coefficient temporal transform is triangular with unit determinant, so its additional conditional log-Jacobian is zero. The spatial normalization \(\log\det\Omega_{O_bO_b}\) remains mandatory, as do terms from any additional estimated scale. For an exact stationary extension that scores initial samples, include their joint state covariance and its normalization, using the stable AR state-space model; missing samples then need observed-data marginalization rather than invented observations. Do not mix that exact extension with the conditional baseline in one unlabeled objective trace. A noninvertible high-pass transform defines a transformed-domain likelihood and cannot produce a raw-broadband likelihood by an omitted Jacobian.

If a fixed reference projection imposes an exact channel null space, its retained independent coordinates must already be part of \(P_{\rm fit}\), before AR filtering. Use their dimension in density normalization and their IDs for \(\phi\) and \(\Omega\); physical channel IDs remain separate. A shrinkage ridge does not turn a deterministic reference constraint into an extra independent observation.

### 5.4 Full-array innovation covariance and coupled updates

Estimate \(\Omega\) jointly over the synchronized array/ring's retained fitting coordinates by default where data support it, even when acquisition and mechanical groups are distinct tetrodes. A proposed positive-definite shrinkage family is

\[
\widehat\Omega=(1-\alpha)S_u+
\alpha\operatorname{diag}(S_u)+\varepsilon s_u^2I,
\quad 0\le\alpha\le1,\quad\varepsilon>0.
\tag{10c}
\]

Here \(S_u\) is a robust covariance from simultaneously observed training/development innovations, with common nonnegative row weights so the covariance remains positive semidefinite; \(s_u^2\) is a declared strictly positive robust variance scale after its floor. Select shrinkage, scale floors, and sample-support criteria on development data and freeze them. Pairwise-deletion covariances must not be assumed positive semidefinite. If full-array support is inadequate, retain an explicit lower-support/diagonal approximation and its reason; never equate a mechanics boundary with an evidence-based covariance boundary. Validate both the conditioning of the fitted covariance and held-out innovation statistics.

For a Cholesky factor \(L_bL_b^\mathsf T=\Omega_{O_bO_b}\), the scored innovation is \(L_b^{-1}D_\phi r\). Full-array cross terms couple group updates even if every proposed unit is physically local. Render all templates in original channel coordinates, sum the total prediction, and evaluate each candidate change against the complete affected statistical residual. Use deterministic block updates or an algebraically equivalent conditional computation. Independently optimizing densely whitened four-channel slices is not the same objective. Marginalizing a channel set for a specifically declared standalone analysis also changes the objective and must be recorded.

### 5.5 Adequacy and uncertainty restrictions

Report residual/innovation autocorrelation by fitting coordinate, cross-coordinate correlations at lag zero, cross-lag correlation matrices, mask-boundary behavior, and variance/PSD stability on held-out development blocks. Also retain original-channel voltage diagnostics with their distinct units/domain labels. Freeze lag ranges and summary limits before final evaluation. Explicitly include noise with lagged shared components in negative controls: diagonal coordinate-specific AR plus full instantaneous innovation covariance does not guarantee their removal. Persist `noise_model_inadequate` when these checks fail, and keep any higher-order or multivariate extension a new model comparison.

An effective sample size may summarize temporal redundancy for a diagnostic. Multiplying an iid loss or its Hessian by one effective-sample-size scalar does not reproduce the full temporal/channel covariance, event interactions, or its determinant. Conditional posterior/Hessian calculations must use the actual operator and covariance in (10b), with its initial-state and missingness convention, or remain labeled uncalibrated profile scores. The diagonal P1 baseline must not acquire posterior semantics merely because an ESS correction was added.

A Huber residual can be useful for robust optimization. Unless its properly normalized density and scale treatment are implemented, call its output a robust objective, not an exact Gaussian negative log-likelihood or a calibrated posterior. Robustification must not excuse a nuisance model that systematically absorbs small spikes.

## 6. Background and nuisance constraints

Use a restricted background, such as channel baselines plus a low-rank temporally smooth component:

\[
B_c(t)=b_c+\sum_{r=1}^{R_b}L_{cr}v_r(t).
\tag{11}
\]

Fix or strongly constrain the temporal bandwidth and rank. Inspect whether background coefficients track spike times; that is evidence of signal leakage. On the transformed high-pass path, a constant or minimal background may suffice. On a claimed broadband path, slow signals must be represented or explicitly excluded from the likelihood being optimized.

Artifact regressors should originate from declared channels, known pulses, or constrained bases. A free transient component with the same support and bandwidth as spikes can arbitrarily reassign voltage between neurons and artifacts.

## 7. Full optimization objective

The proposed active-set objective is

\[
\begin{aligned}
\mathcal J={}&\mathcal L_{\rm obs}
 +\lambda_E|\mathcal E|+\lambda_U N_{\rm active}
 +\mathcal R_{\rm amp}+\mathcal R_{\rm wave}
 +\mathcal R_{\rm history}+\mathcal R_{\rm refractory}\\
 &+\mathcal R_{\rm mech}+\mathcal R_{\rm time}
 +\mathcal R_{\rm background}.
\end{aligned}
\tag{12}
\]

This is a finite-dimensional approximation to the stated inverse problem. Its minimum is not promised to be global. In P2, \(\mathcal L_{\rm obs}=\mathcal L_{\rm AR}\) with the fixed scoring domain and conditional-prefix convention above. The observation term is summed over valid scored observations. Accumulate it across chunks exactly once; do not make a short chunk's per-sample mean have the same weight as a long chunk's total unless that weighting is explicitly intended.

Useful initial priors include a bounded distribution for \(\log(\texttt{amplitude\_rel})\) centered at zero in the canonical gauge and a smooth waveform penalty. The positive-amplitude domain and unit baseline are part of P0-02's schema, even before P2-02 implements the log prior. Distinguish an event-count penalty from an amplitude penalty: unrestricted amplitude shrinkage can encourage combining genuinely different units into one waveform family.

Active assigned production events have strictly positive relative amplitudes within finite bounds. Zero amplitude denotes an inactive/deleted legacy or proposal event and must never be passed to `log` or serialized as an active production event. The simpler reference permits a nonnegative coefficient during its conditional update; that does not enlarge the production log-prior domain. Unresolved event records use null amplitude plus an explicit status; each active candidate in an alternative hypothesis carries its own positive unit-relative amplitude.

Two constraints fix two different scale ambiguities. First, normalize the baseline shape on \(Q_i\) as in (1a), fixing shape versus baseline. Second, require the median log relative amplitude of sufficiently supported eligible calibration events \(\mathcal C_i\) to be zero, fixing baseline versus event amplitude. Freeze and record the calibration interval, event-selection rule, minimum support and exclusion policy using training/development data only. With \(g_i=\exp[\operatorname{median}_{e\in\mathcal C_i}\log a_e]\), canonicalization is \(a'_e=a_e/g_i\), \(b'_i=g_ib_i\), \(S'_i=S_i\); the derived voltage field becomes \(F'_i=g_iF_i\). This preserves every rendered event. A subsequent baseline-shape normalization must absorb its norm into \(b_i\) and transform any waveform-variation coefficients consistently; never normalize each event's shape independently. Units without adequate calibration support retain an explicit positive declared reference baseline and an insufficient-support status, rather than pretending the median gauge was estimated.

Persist `baseline_amplitude_uv` with the unit/template version, not one independently fitted baseline per event. Once a fit is finalized, a changed baseline or reference grid creates a new version and transforms all linked event amplitudes and relevant uncertainty together. For a fixed \(b_i\), legacy bounds \([L_{\rm uV},U_{\rm uV}]\) become relative bounds \([L_{\rm uV}/b_i,U_{\rm uV}/b_i]\), and an amplitude density transforms as \(p_a(a)=b_i p_A(b_i a)\). A prior defined on log amplitude has its corresponding declared measure and Jacobian. Recomputing a canonical gauge is not permission to change a physical prior, retain stale bounds, or compare differently parameterized MAP densities as though the prior term were unchanged.

Use a soft, unit-specific refractory prior by default. A hard exclusion, if offered, applies within a unit and is declared in configuration. There is no global refractory exclusion across different neurons; simultaneous events are allowed. A hard prior must not erase a physiologically relevant burst merely because it conflicts with a default threshold.

\(\lambda_E\), \(\lambda_U\), prior widths, and waveform ranks are selected on development data and frozen for final evaluation. They must not be tuned against the final test labels. An information criterion is an optional selection heuristic; do not describe an arbitrary penalty as a mathematically derived marginal likelihood.

## 8. Deterministic block solver

### Initialization

1. Validate units, channel order, segments, masks, gains, and geometry provenance.
2. Build the declared transformed-voltage view and fixed initial noise estimate. P1 uses preliminary robust noise estimates for proposal whitening; the full P2-05 AR/innovation likelihood is qualified before P2-01. A proposal transform does not silently upgrade the P1 likelihood.
3. Generate candidates with deterministic extrema or matched filtering and stable tie-breaking. Use only a short within-channel deduplication rule at this stage; preserve possible cross-unit overlaps.
4. Extract informative snippets using a fixed temporal sampling policy. Use the specified noise-whitened, sign-canonicalized PCA plus qualified pinned ISO-SPLIT baseline in `04_inference_algorithm.md`, then fit original-coordinate prototypes. The input ordering, eigenspace degeneracy rules, native settings, artifact hash, and cluster-label mapping are part of the initializer. A seed alone is not its reproducibility contract.
5. Normalize waveform/amplitude gauges. Start all unsupported geometry variables frozen at their reference values.

### An optimization sweep

1. **Propose events:** inspect the current residual and each active template's score. Rank proposals by declared score, then segment, time, group, and unit ID.
2. **Resolve local overlap proposals:** begin with events whose physical waveform supports overlap on at least one channel, but treat those components only as proposal/block-update neighborhoods. The full composed observation/filter/AR support and dense innovation precision can couple events on different physical channels or adjacent times. Expand a joint solve according to those statistical interactions, or use explicit conditional block updates against the full affected residual; do not factor the likelihood or posterior by physical components. Include deletion and replacement alternatives. Large blocks may require a capped beam or bounded iterative method; report truncation.
3. **Propose early burst reassignment:** before finalizing history-dependent waveforms, rank same-group split-burst merge proposals from 2–10 ms CCG asymmetry plus aligned channel footprints. Recompute the history under each joint hypothesis; preserve coupled-distinct-cell and burst-plus-overlap alternatives. A CCG is proposal evidence only.
4. **Update waveforms:** fit a regularized dictionary from assigned events with the residual contribution of other units accounted for. Enforce the field and gauge constraints after the update. Iterate topology and history rather than treating initially split assignments as fixed observations.
5. **Update restricted background:** use a bandwidth-limited basis and fixed rank. Check spike leakage diagnostics.
6. **Update enabled geometry:** hold waveform coefficients fixed during each motion step, use bounded steps, and evaluate identifiability diagnostics. Then refit events before another waveform update.
7. **Propose births, merges, splits, and deaths:** accept only against the declared penalized objective and held-out development criterion, with deterministic tie-breaking and a minimum evidence rule. Include P2-06 cross-group joint-fit proposals when their statistical evidence supports a larger inference neighborhood; do not make a shared-unit label or mechanical edge from a correlation threshold. Validation measures scientific accuracy separately.
8. **Record and check:** recompute the full affected statistical objective, including full-array covariance cross terms; roll back nonfinite or unacceptable updates. Save accepted objective components, event counts, history/neighborhood changes, lineage, motion bounds, and stopping reason.

For a differentiable block, use a documented line search or trust-region limit; a fixed optimizer step is not guaranteed to decrease (12). A monotonic check alone does not guarantee correct units, but it does expose inconsistent residual updates and objective accounting.

Stop when accepted objective improvement, latent-variable change, and residual diagnostics meet declared tolerances for a fixed number of sweeps, or when the budget is exhausted. A budget exit is not convergence. Report it explicitly.

### Continuous-time updates

Keep event windows and their ownership fixed during each small differentiable update, with sufficient support for the permitted movement. Moving \(\delta\) across the \([-0.5,0.5)\) boundary requires a canonical reindexing of the segment-local \(n\) and \(\delta\), preserving \(\tau\). Rebuild local support after reindexing without crossing the source segment. The scientific cubic B-spline renderer must have continuous first and second time derivatives at interior knots and at compact-support boundaries; check both against independent evaluations, including exact knot locations. Use algebraically differentiable expressions (for example `x*x` rather than `abs(x)**2` at zero) and test PyTorch's second derivatives, not only function values. Third derivatives may jump. Only the legacy linear oracle uses one-sided checks at its nonsmooth knots.

### Streaming and chunks

Read bounded chunks with halos at least as large as waveform support plus fixed-transform and AR history support. Each event and scored observation has a unique owner in the non-halo interior. Halo events influence reconstruction but are not emitted twice. Chunk boundaries do not reset AR history, add burn-in, or change the full-array covariance domain. Neighboring chunks share a frozen parameter snapshot during a pass; global sufficient-statistic reductions use stable ordering. Never fit independent chunk dictionaries and silently concatenate their unit IDs.

## 9. Identifiability and gauge diagnostics

Before enabling geometry, enumerate every free parameter and known invariance:

| Ambiguity | Required control |
| --- | --- |
| Template shape, unit baseline and relative event amplitude | Fixed reference-grid shape norm, recorded unit baseline, median-log calibration gauge and consistent rescaling/versioning. |
| Joint spatial translation/rotation | Anchored contact frame; fixed nominal layout; explicit allowed axes. |
| Pose versus deformation | Deformation basis excludes rigid-body modes. |
| Spatial basis centers versus source coordinates | Keep one representation fixed; do not fit redundant translations. |
| Motion versus flexible time-varying waveform | Restricted waveform-state family and motion-negative controls. |
| Unit permutation | Stable canonical export order and identity lineage. |
| Duplicate units | Duplicate-template proposals, event reassignment checks, and merge evidence. |
| Low-rank factor rotation | Normalize or use an unfactorized coefficient representation. |

For a local parameter block \(\eta\), examine the singular values of the whitened observation Jacobian \(J_{\eta}\), after removing gauges. A small singular value indicates a weakly observed direction. The prior contributes curvature but does not change the observational rank. Report likelihood-only and posterior-penalized curvature separately.

Profile the objective along questionable motion axes and repeat fits across a declared prior-strength grid. Stable fit with very different positions implies weak identification. Mark those axes unsupported, retain fixed geometry for the public output, and preserve the experimental estimate as a diagnostic only.

Tiny confidence intervals obtained solely from a strong prior are not evidence that the data determine an electrode trajectory.

## 10. Event ambiguity and uncertainty

### 10.1 Useful first-stage scores

For an accepted event, compute the local fit improvement when it is included versus removed and the margin against plausible replacements. Reoptimize neighboring nuisance amplitudes consistently in both cases. Record whether alternatives were exhaustive or truncated.

These are reproducible diagnostic scores. They are not probabilities. A good fit can be produced by an incorrect or incomplete dictionary.

### 10.2 Local hypothesis sets

For an ambiguous component, evaluate hypotheses such as:

- no spike;
- a spike from A;
- a spike from B;
- two spikes, A and B, with distinct or coincident times;
- an explicitly supported artifact explanation;
- an unresolved/background class.

The two-spike hypothesis matters: collision inference is not a categorical selection of one neuron per detection window. Keep hypothesis-level dependencies; independent marginal event scores may otherwise imply impossible or inconsistent combinations.

Physical overlap neighborhoods are not independent posterior factors. Dense innovation precision and temporally expanded operator support can couple separate physical neighborhoods. A local hypothesis calculation must include those dependencies or explicitly condition on the other blocks and report that conditional scope; multiplying independently normalized local scores is not a full joint posterior.

If a proper local probability is implemented, define

\[
p(H\mid Y_{\rm local})\propto p(H)
\int p(Y_{\rm local}\mid H,\xi)\,p(\xi\mid H)\,d\xi.
\tag{13}
\]

\(\xi\) includes the nuisance amplitudes, timing offsets, and supported waveform variation. Analytic integration, declared deterministic quadrature, or a checked Laplace approximation can make the computation reproducible. Different-dimensional hypotheses require their priors and integration volume to be handled consistently.

Taking `softmax(-optimized_loss)` omits this integration and selection context. Label it `normalized_hypothesis_score` unless the probability model and its approximation justify a stronger interpretation. All local probabilities remain conditional on the fitted dictionary, motion, and candidate universe unless those uncertainties are also integrated. Amplitude uncertainty must name its coordinate: intervals for `amplitude_rel` are dimensionless and conditional on a stated baseline unless its uncertainty is propagated. A physical coefficient is \(A_e=b_i a_e\); uncertainty in both factors requires their joint covariance or joint hypotheses, not multiplication of independent marginal error bars. Any transformed covariance uses the appropriate Jacobian and preserves correlations with template and baseline parameters. A reference-grid scale interval is not automatically a peak-voltage interval.

### 10.3 Calibration

Calibrate on independent recordings with held-out biological units and, when available, reliable paired measurements. Report Brier score, log loss where appropriate, reliability curves, interval coverage, and subgroup performance for overlap, burst position, motion speed, SNR, and probe family. Use session-level resampling or grouping for uncertainty estimates; adjacent spikes are not independent validation subjects.

If only synthetic labels exist, state `synthetic_calibration`. If no calibration exists, emit scores with `calibration_status: uncalibrated`. An abstention flag is preferable to manufactured certainty. The recent awake study [S07] motivates this work but does not supply universal calibration for this model.

## 11. Optional amortization without changing the model

Let the explicit inference engine be \(\operatorname{Solve}(Y,\eta_0;\mathcal M)\), with model family \(\mathcal M\). A trained encoder proposes

\[
\eta_0=f_\phi(Y,\text{geometry metadata},\text{mask},\text{noise statistics}).
\tag{14}
\]

At inference, weights \(\phi\) remain fixed. The same objective and constraints refine \(\eta_0\). This is an encoder-only acceleration experiment. If optional learned forward weights are later introduced, assign a new \(\mathcal M\) identifier and benchmark that change independently.

The first training targets can include converged solver states and independent simulation truth. Solver-generated targets are pseudo-labels with possible systematic errors. Store their convergence status, objective, ambiguity, and generator provenance. Exclude unresolved targets or train with explicit soft/partial supervision; do not treat every solver output as truth.

Use splits by animal, session, laboratory, probe geometry, and simulator morphology where feasible. Overlapping windows from the same recording cannot straddle train and validation splits. Include a standalone initializer fallback whenever the encoder is unavailable, out of distribution, or worsens the accepted objective. The fallback's behavior must be executable, not a documentation-only claim.

A faster initializer may improve wall time, convergence frequency, or both. It does not convert an approximate optimizer into an exact one, and real-time operation remains a measured engineering target.

## 12. Mathematical acceptance tests

These tests supplement the broader validation protocol:

1. **Superposition:** summing isolated noiseless events exactly matches their direct multi-event reconstruction under the same operator.
2. **Amplitude consistency:** waveform/amplitude gauge transformations preserve predicted voltage and are accompanied by equivalent prior treatment.
3. **Timing:** a fractional-time event is recovered within a declared accuracy target appropriate to noise and interpolation; an optimizer stopping tolerance is not that accuracy target. Canonical sample reindexing leaves time unchanged.
4. **Gradient and curvature checks:** P0-03 cubic B-spline waveform, event-time, and enabled motion derivatives agree with independent double-precision evaluations and finite differences; first and second time derivatives are continuous at knots and compact-support edges. V1 linear interpolation retains its separate almost-everywhere/one-sided compatibility tests.
5. **Mask semantics:** changing invalid values cannot change a fit; missing channels do not leak through whitening.
6. **Mechanics null space:** a shared translation has zero deformation energy, relative contact movement has positive energy for positive connected edges, and disconnected groups remain uncoupled.
7. **Temporal scaling:** equivalent motion represented with different knot spacing yields the same intended prior within integration tolerance.
8. **Objective accounting:** chunked and whole-clip costs agree; halos neither add observations nor emit duplicate events.
9. **Overlap:** no global refractory rule suppresses simultaneous spikes from different units.
10. **Identifiability negative control:** indistinguishable field/motion configurations are not reported as uniquely recovered physical trajectories.
11. **Background leakage:** adding the background model does not erase known small injected spikes under the declared test conditions.
12. **No oracle path:** the sorting entry point cannot read generator labels, true templates, true geometry trajectories, or true unit counts during an unknown-template benchmark.
13. **AR likelihood accounting:** synthetic stationary AR noise verifies innovation filtering, operator order, conditional prefixes, covariance/log-determinant terms, and gap/mask resets. Whole-run and chunked scores agree; changing masked values cannot change a fit. The same operator transforms prediction and observations.
14. **Full-array covariance:** correlated tetrode noise is retained across mechanical group boundaries, observed marginals use covariance submatrices, and a local-template update agrees with direct evaluation of the full affected likelihood. Independent fits of spatially whitened slices are a negative control.
15. **Cross-lag inadequacy:** a noise generator outside the coordinate-specific AR family triggers the declared residual-correlation limitation rather than apparently calibrated posterior confidence. An ESS rescaling is not an allowed substitute.
16. **Joint identity hypotheses:** split burst leaders/followers recover their history under a proposed merge; coupled distinct cells and burst-plus-overlap remain alternatives. Cross-group correlation proposes a neighborhood only, and immutable acquisition/mechanical metadata survives acceptance and rollback.
17. **Schema v2 clock invariance:** a v1 storage-global event round-trips through the isolated adapter to a v2 segment-local event with unchanged fractional offset and acquisition time, including nonzero segment starts and integer-offset recanonicalization.

Passing these checks verifies implementation properties under stated fixtures. Biological validity and broad generalization require the independent evaluation gates in the implementation plan.

## References used here

Reference IDs resolve to the primary-source list in [01_scientific_basis.md](01_scientific_basis.md). The formulas above are this package's proposed model and engineering contract. They should be revised through explicit architecture decisions when experiments show that a simpler or better-identified family is preferable.
