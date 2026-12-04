# Slitless (grism) spectroscopy: extraction, decontamination and redshift problems, and current methods (as of Dec 2026)

Provenance notes for the report writer:
- Numbers were read from arXiv HTML full text of the cited papers unless marked "(search snippet)" or "(abstract only)". Items marked that way were not checked against the full text.
- "Real data" vs "simulation" is stated on each performance number.
- Euclid papers: SIR Q1 = arXiv:2503.15307 (A&A 711, A6, 2026); SPE Q1 = arXiv:2503.15308 (A&A 711, A7, 2026); SPE DR1 = arXiv:2611.17960; cross-contamination pixel sims = arXiv:2606.24697; Bypass/FastSpec end-to-end sims = arXiv:2610.26990.
- No data archive was queried.

## 1. Contamination: how each pipeline models overlapping spectra, and how well it works

### Takeaway
Every production pipeline (Euclid SIR, aXe, grizli, JWST `wfss_contam`) uses the same recipe: take direct-image morphology (segmentation map or thumbnail), assume a smooth contaminant spectrum (flat, broadband power law, or low-order polynomial), disperse it, and subtract. None models contaminant emission lines from first principles, sources missing from the direct image, or colour gradients. Euclid Q1 publishes no decontamination residual statistics, and pixel-level simulations show bright contaminants (H_E < 19) cut redshift success by about 25%.

### Cited Findings

Euclid SIR (Q1, real-data pipeline description)
- Contaminants are drawn from the MER photometric catalogue, limited to H_E <= 22.5 in Q1 (fainter detections were judged likely spurious, e.g. persistence). Typically 10-30 sources overlap each ~531 x 5 pixel first-order spectrogram, more in clusters (Sect. 2.3.6) — [Copin et al. 2025, arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- 1D contaminant model: a power-law continuum fitted to the contaminant's own spectrogram over uncontaminated wavelengths, with >>5 sigma lines masked and re-added as Gaussians. This is accepted only if it matches J_E and H_E broadband fluxes within 10%, which holds for "only a few percent" of sources. Otherwise a double power law through Y, J, H broadband fluxes is used (single power law through 2MASS J, H for saturated sources <~16 mag) — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- 2D contaminant model: Gaussian fits to MER J_E thumbnails, degraded to the spectroscopic PSF with a wavelength-dependent Gaussian kernel. Saturated sources are treated as point sources, which the authors call inaccurate for bright nearby galaxies — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- Orders: only first-order contaminants are modelled and subtracted. Zeroth orders are masked with a conservative box (the zeroth order drops below Poisson background at J_E = 19.5); extended bright galaxies can leave unmasked zeroth-order flux. Orders -1 and +2 are not decontaminated (future work) — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- Subtraction is pixel by pixel per dither; pixels where the contaminant model exceeds 10% of the target flux are flagged and excluded from extraction. Surviving residuals, zeroth-order diffraction spikes, ghosts and bad pixels are left to sigma clipping in the dither combination — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- The paper states that cross-contamination and self-contamination mitigation are "still active fields of research" (Sect. 1) — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)

Euclid cross-contamination impact (pixel-level simulation, official pipeline SIR 4.6.2 / SPE 1.1)
- Adding contaminants brighter than H_E = 19 lowers redshift success rate by about 25% relative to H-alpha-only simulations; 19-20 mag adds a smaller loss; beyond H_E = 20 the success rate is flat within errors (slope about -0.01 per mag) — [Euclid Collaboration 2026, arXiv:2606.24697](https://arxiv.org/abs/2606.24697)
- Each spectrum is overlapped by about 4-7 other H-alpha-sample spectra per exposure, depending on density; these are faint (mean H_E about 21.5) and produce no detectable density dependence at current statistics — [arXiv:2606.24697](https://arxiv.org/abs/2606.24697)
- Contaminants at the same redshift as the target sample (0.9 < z < 1.8) account for about 4% of the total cross-contamination degradation (order-of-magnitude estimate, 34-50% relative error). This component cannot be removed with a visibility mask and "requires specific mitigation strategies" because it gives a density-dependent selection bias — [arXiv:2606.24697](https://arxiv.org/abs/2606.24697)
- About 50% of spectra are observed at least three times at all wavelengths and about 32% four or more times. Requiring exactly four observations raises success by about 10% but removes about 36% of sources — [arXiv:2606.24697](https://arxiv.org/abs/2606.24697)
- Simulation caveats: noiseless idealised photometric cutouts, first order only (no zeroth or second orders), no stars, unclustered contaminants. Results are therefore optimistic — [arXiv:2606.24697](https://arxiv.org/abs/2606.24697)
- Purity is very sensitive to contamination-induced false lines: if H-alpha emitters are about 2% of spectra and 1% of non-emitters are misclassified as emitters, purity falls to about 67% (illustrative calculation, Sect. 2.1) — [arXiv:2606.24697](https://arxiv.org/abs/2606.24697)
- Early Euclid data: zeroth-order images can mimic emission lines, and contamination from overlapping spectra caused spurious detections — [Euclid Collaboration 2026, arXiv:2610.26990](https://arxiv.org/abs/2610.26990)

HST: aXe and grizli
- The original 3D-HST aXe "fluxcube" contamination model assumed a flat spectrum with no fitting; an iterative refinement using the observed spectra was listed as planned (search snippet) — [Brammer et al. 2012, arXiv:1204.2829](https://arxiv.org/abs/1204.2829)
- grizli: first pass assigns each object a flat f_lambda spectrum normalised to its direct-image flux within its segmentation polygon; a second pass fits a third-order polynomial to each spectrum after subtracting neighbours, iterated about three times (search snippet, GLASS description) — [arXiv:1906.00008](https://arxiv.org/abs/1906.00008)
- Typical grizli cuts: flat models for sources brighter than about 25-26 AB, polynomial refinement for sources brighter than about 24-25 AB (search snippet) — [arXiv:2503.04884](https://arxiv.org/abs/2503.04884); [arXiv:2505.14025](https://arxiv.org/abs/2505.14025)
- Stated weaknesses of these approaches: basic model subtraction handles only continuum, not emission lines or unmodelled contaminants such as hot pixels; grizli cannot model contaminants absent from the direct image — [Bella et al. 2025, arXiv:2512.16324](https://arxiv.org/abs/2512.16324)

LINEAR / slitlessutils
- LINEAR solves a single large sparse linear system (LSQR) for all source spectra over multiple orients and dithers, so contamination is part of the model and not a heuristic correction — [Ryan, Casertano & Pirzkal 2018, arXiv:1801.03936](https://arxiv.org/abs/1801.03936)
- slitlessutils docs: linear reconstruction recovers the highest spectral resolution in the data at the cost of more compute and multi-orient data; its uncertainties "are generally underestimated" (search snippet) — [slitlessutils multi-orient docs](https://slitlessutils.readthedocs.io/en/latest/multi.html)
- Criticism: global, computationally heavy, sensitive to noise and unmodelled sources — [arXiv:2512.16324](https://arxiv.org/abs/2512.16324)

JWST
- `wfss_contam` disperses each segmentation-map source's direct-image pixels with a flat spectrum by default. Options: multi-band flux cube (linear interpolation in wavelength) or Legendre polynomial fits with L2 regularisation, brightest first; more than two iterations gives little benefit. All orders in the reference file are simulated — [JWST pipeline docs](https://jwst-pipeline.readthedocs.io/en/latest/jwst/wfss_contam/description.html)
- STScI known issues: the pipeline is best suited to sparse fields; `wfss_contam` is off by default with discrepancies under investigation; the correction uses single-band photometry; the NIRISS contamination model is not yet validated (search snippet) — [NIRCam WFSS known issues](https://jwst-docs.stsci.edu/known-issues-with-jwst-data/nircam-known-issues/nircam-wfss-known-issues); [NIRISS WFSS known issues](https://jwst-docs.stsci.edu/known-issues-with-jwst-data/niriss-known-issues/niriss-wfss-known-issues)
- Community review (2026 WFSS workshop): the NIRISS pipeline uses polynomial templates iterated like grizli over all objects above a magnitude limit; Sleuth models only the sources that contaminate a chosen target — [arXiv:2609.23148](https://arxiv.org/abs/2609.23148)

Euclid-specific alternatives
- Bella et al. propose local (per-object) blind-source-separation and beamforming decontamination using Euclid's four dispersion directions (0, 180, 184, -4 deg) and J-band direct images. On 100 simulated objects (SC8 sims, 0.9 < z < 1.8, H-alpha flux > 1e-16, 20-23.5 AB) the best method (LC-LCMP) gives a signal-to-interference improvement of 10.75 +/- 6.51 dB and RMSE 0.26 +/- 0.17, versus 2.19 dB and 0.76 for an NMF baseline. No comparison against the SIR pipeline, grizli or LINEAR; simulation only — [arXiv:2512.16324](https://arxiv.org/abs/2512.16324)
- GELSA (ELSA project, Gabarra et al. 2026) is a Python package that resamples NISP-S frames into 2D/1D spectra and emission-line maps with drizzle; it is an extraction/resampling tool (search snippet) — [arXiv:2611.16504](https://arxiv.org/abs/2611.16504); [ELSA project](https://elsa-euclid.github.io/)

Roman
- The HLSS reference simulations (4 deg^2, 0 < z < 3) attribute incompleteness to sources near the detection limit and to emission lines blending with nearby objects (search snippet) — [Wang et al. 2022, arXiv:2110.01829](https://arxiv.org/abs/2110.01829)
- A Roman SN host redshift study using grizli notes it omits a wavelength-dependent PSF and simulates only the first order (search snippet) — [arXiv:2512.09993](https://arxiv.org/abs/2512.09993)
- Roman SN prism simulations: isolated SNe Ia recovered to about 25 mag at z = 1.1, but extraction "degrades significantly" with overlapping host and neighbour spectra — [arXiv:2609.23148](https://arxiv.org/abs/2609.23148)

### Inferences
- The shared weak point is the contaminant spectral model: a broadband power law cannot reproduce a neighbour's emission lines, so a neighbour's line can survive subtraction and appear as a fake line in the target. Euclid mitigates only very strong (>>5 sigma) lines and only when the spectrogram-based fit passes, which is a few percent of sources.
- Euclid's contaminant list stops at H_E 22.5 while targets include H-alpha emitters with mean H_E about 21.5 and contaminant populations peaking near H_E about 23, so a faint unmodelled contamination floor exists by construction.
- A learned contaminant-spectrum prior (SED plus lines conditioned on multi-band imaging) addresses exactly the assumption all pipelines share.

### Gaps
- No published Euclid number for the fraction of pixels or spectra flagged as contaminated or masked for zeroth orders was found in the Q1 SIR text read. Indirect indicators only: 3.778 M of 4.314 M extracted Q1 spectra have at least one valid pixel and 2.343 M have >= 300 of about 531 valid pixels.
- No published decontamination residual statistics (e.g. fractional residual vs contaminant magnitude) on real Euclid data were found.
- aXe (Kuemmel et al. 2009) Gaussian vs fluxcube contamination modes and pyLINEAR details were not verified against primary sources in this session.
- A dedicated GELSA paper (Gabarra et al. 2026) was not located; whether it includes a contamination forward model is unverified.
- Roman official grism pipeline contamination treatment: no primary description found.

## 2. Forward modelling vs box/optimal extraction; multi-orientation fitting and cost

### Takeaway
Euclid Q1 uses plain averaged-sum box extraction in a virtual slit, not optimal extraction, and relegates forward modelling to "selected targets" for compute reasons. Multi-orient linear reconstruction works on HST with about 5 orientations (up to 10 for complex galaxies), but Euclid has only four near-degenerate directions (0, 180, +/-4 deg) and published per-object cost figures are essentially absent.

### Cited Findings
- Euclid Q1 extraction: single-step resampling (rotation, curvature, wavelength solution) with a 4x4 tanh kernel onto 531 pixels of 1.34 nm; virtual slit of 5 pixels for point-like sources and 5-31 pixels from the MER semi-major axis for extended ones; averaged summation over unmasked pixels. Optimal profile-weighted extraction is not implemented in Q1 — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- A 5-pixel aperture loses about 5% of flux; optimal profile-weighted extraction is recommended to reduce losses — [arXiv:2606.24697](https://arxiv.org/abs/2606.24697)
- Euclid observes each source about four times: grisms RGS000 and RGS180 with tilts of 0 and +/-4 deg, 549.6 s each. In Q1 about 92% of combined spectra use 3-4 dithers — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- Dither combination is an inverse-variance mean with iterative clipping of pulls |p| > 4; plain mean and plain median were both rejected as inadequate — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- SIR assumes spectral separability C(x,y,lambda) = I(x,y) S(lambda), valid for unresolved or uniform sources; relaxing it requires forward modelling (Outini & Copin 2020) — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- Compute: SIR is >150,000 lines of Python/C++; memory and CPU limits constrain algorithm choice; advanced decontamination and forward modelling are reserved for a subset of the about 50,000 sources per NISP-S exposure. No runtimes are given — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- slitlessutils linear reconstruction: "Typically 5 orientations are sufficient", up to 10 for a complex galaxy; objects linked by spatial overlap are solved together — [arXiv:2609.23148](https://arxiv.org/abs/2609.23148)
- Roman kinematic lensing forward modelling: HLWAS medium tier has four roll angles with two exposures each; for contamination-free kinematics two roll angles 180 deg apart are optimal — [arXiv:2609.23148](https://arxiv.org/abs/2609.23148)
- Roman deep time-domain tier has 72 position angles over 1-2 years, enabling cube inversion from multi-roll data — [arXiv:2609.23148](https://arxiv.org/abs/2609.23148)
- ROSSINI reconstructs IFS-like cubes by tomographic inversion from multiple rotation angles, reporting percent-level accuracy in numerical experiments at low cost (no cost figures) — [arXiv:2609.23148](https://arxiv.org/abs/2609.23148)
- Flux-cube reconstruction extension of LINEAR (Griggio et al. 2026, with Ryan, Pirzkal, Casertano) exists (search snippet; results not read) — [arXiv:2606.09974](https://arxiv.org/abs/2606.09974)
- Single dispersion direction is a known hazard: FRESCO source S1 had grism z = 5.58 revised to 3.2439 with IFU data because a neighbour's trace overlapped; EIGER's two-direction design lets real lines be cross-checked (search snippet) — [arXiv:2601.02220](https://arxiv.org/abs/2601.02220); [arXiv:2306.05448](https://arxiv.org/abs/2306.05448)
- The review identifies "faster numerical methods and tailored approaches" as a stated need for scaling to Euclid and Roman (Momcheva talk) — [arXiv:2609.23148](https://arxiv.org/abs/2609.23148)
- Local per-object methods are parallelisable; the beamformer variant runs in about half the time of least-squares variants (relative only) — [arXiv:2512.16324](https://arxiv.org/abs/2512.16324)

### Inferences
- Euclid's four directions are two anti-parallel pairs separated by only 4 deg, so cross-dispersion information is weak. A contaminant offset along the dispersion axis is displaced by the 180 deg flip but not rotated out of the trace, which limits LINEAR-style inversion compared with HST programmes at 5+ well-spread orients.
- Because no public per-object or per-field timing exists for forward-modelling approaches at Euclid scale (about 50,000 sources per exposure), an amortised (neural) forward-model inversion would be benchmarked against an undocumented baseline; measuring that baseline is itself a contribution.

### Gaps
- No published wall-clock or CPU-hour figures for SIR, grizli full-field modelling, or LINEAR at survey scale were found.
- Whether DR1 SIR implemented the optimal extraction promised in the Q1 paper is unverified (DR1 SIR paper not located or read).
- LINEAR's own statements on minimum orients and conditioning were not read from the primary paper.

## 3. Redshift measurement: purity, completeness, single-line problem, interlopers, use of photometry

### Takeaway
On real data, Euclid spectroscopy alone reaches about 75-80% correct redshifts in the target range only after hard cuts (probability > 0.99 plus flux/S/N cuts), and without cuts only 14% of Q1 galaxy redshifts agreed with DESI. Noise spikes interpreted as H-alpha (pushed into the target range by an H-alpha prior) are the dominant failure, followed by [O III] and [S III] line interlopers. Photometry is not used inside SPE; applying a photo-z consistency cut afterwards lifts correct fractions to 98% in DR1.

### Cited Findings

Requirements and targets
- Requirement: 45% completeness and 80% purity for H-alpha S/N > 3.5 and FWHM <= 0.5 arcsec, i.e. fewer than 20% spurious redshifts — [Le Brun et al. 2025, arXiv:2503.15308](https://arxiv.org/abs/2503.15308)
- Simulations point to an optimum near 80% purity and 50% completeness, implying about 20% interlopers (search snippet) — [arXiv:2511.20856](https://arxiv.org/abs/2511.20856)
- With interlopers present, Alcock-Paczynski parameters are largely insensitive but the growth rate picks up a 1-3% systematic (simulation; search snippet) — [Risso et al., arXiv:2505.04688](https://arxiv.org/abs/2505.04688)

Q1 (real data vs DESI in EDF-N; 25,469 matched objects)
- SPE fits galaxy, star and quasar models (6 BC03 continua, 14 line-ratio templates, 1 SDSS quasar template, 36 stellar templates), stores up to five solutions, and applies an H-alpha prior: the PDF is divided by 1000 outside 0.9 < z < 1.8 — [arXiv:2503.15308](https://arxiv.org/abs/2503.15308)
- Success rate for galaxies at 0.9 < z < 1.6: 14% with no cut, 27% at spe_z_prob >= 0.99, 61% adding H-alpha S/N > 3.5, 75% for S/N > 5, 85% adding flux > 2e-16 erg/s/cm^2 and line width < 680 km/s — [arXiv:2503.15308](https://arxiv.org/abs/2503.15308)
- Cosmological selection: 64% / 75% / 82% at probability 0.9 / 0.99 / 0.999 with SPE classification; 72% / 83% / 89% when the input is known to be galaxies (0.9 < z < 1.6); 67% / 78% / 85% for 0.9 < z < 1.8 — [arXiv:2503.15308](https://arxiv.org/abs/2503.15308)
- Outside the H-alpha range success is 8% at 0.1 < z < 0.9 and 2-3% at z > 1.8 — [arXiv:2503.15308](https://arxiv.org/abs/2503.15308)
- Accuracy: median offset 2.4e-5 and RMS 7e-4 in dz/(1+z) for 0.9 < z < 1.8; 4.9e-4 for flux > 2e-16 — [arXiv:2503.15308](https://arxiv.org/abs/2503.15308)
- Misidentification peaks seen in (1+z_SPE)/(1+z_DESI): H-alpha taken as [O II] (ratio 1.76), H-alpha taken as Pa-alpha (0.51), [S III] 9530 taken as H-alpha (0.68), H-alpha taken as H-beta (1.34); no [O III] peak was seen in Q1. Noise interlopers are spread broadly and pushed into the target range by the prior — [arXiv:2503.15308](https://arxiv.org/abs/2503.15308)
- Classification: 80% of DESI galaxies classed as galaxies; 49% of stars and 77% of quasars are classed as galaxies — [arXiv:2503.15308](https://arxiv.org/abs/2503.15308)
- Most spectra have one spectral feature or none (abstract); at most about 100,000 target-range redshifts were expected in Q1, about 2% of delivered spectra — [arXiv:2503.15308](https://arxiv.org/abs/2503.15308)
- For fluxes of 2-2.5e-16, mean H-alpha S/N is 6 and more than 70% have S/N > 3.5 — [arXiv:2503.15308](https://arxiv.org/abs/2503.15308)
- Completeness could not be estimated in Q1; SPE uses no photometric prior or photo-z; ML reliability estimators beat the current method on simulations but need real deep-field training data — [arXiv:2503.15308](https://arxiv.org/abs/2503.15308)

DR1 (real data; >160 M EWS redshifts, 7.0 M in EDFs, H_E < 23.5, about 1900 deg^2)
- Above probability 0.99 about 75% of redshifts are correct at 0.84 <= z < 1.6 versus DESI, staying below 80% overall; a tailored spectroscopy-only selection reaches the 80% purity requirement — [Euclid Collaboration 2026, arXiv:2611.17960](https://arxiv.org/abs/2611.17960)
- Interlopers in the Wide Survey: noise peaks mostly read as H-alpha; [O III] interlopers about 12 times fewer than correct redshifts; [S III] 9532 about 44 times fewer; Pa-beta, He I, H-beta, [O II] rarer — [arXiv:2611.17960](https://arxiv.org/abs/2611.17960)
- In the deep field, blue grism plus depth nearly eliminate line interlopers by avoiding single-line redshifts — [arXiv:2611.17960](https://arxiv.org/abs/2611.17960)
- Photo-z as a post-hoc filter: keeping objects whose SPE redshift lies in the PHZ 95% interval gives >80% correct at probability 0.99 and 98% for 0.84 < z < 1.6 — [arXiv:2611.17960](https://arxiv.org/abs/2611.17960)
- Visual inspection of about 4000 EDF-N objects: 1.3% uncertain, 17.4% marginal, 50.9% reliable, 30% secure; a high-quality subsample of 3863 objects agrees with DESI at 98.9% — [arXiv:2611.17960](https://arxiv.org/abs/2611.17960)
- Galaxy class purity versus DESI is 64.6% (EWS) and 78.6% (EDS); 35,082 DESI stars are classed as galaxies versus 21,997 as stars — [arXiv:2611.17960](https://arxiv.org/abs/2611.17960)
- Redshift scatter improved by more than 2x over Q1 (sigma about 0.4e-3). H-alpha fluxes: EWS vs EDS median difference -2 (+19, -26)% — [arXiv:2611.17960](https://arxiv.org/abs/2611.17960)
- The ML reliability parameter (spe_z_rel) was trained on EL-COSMOS simulations and is "not optimal" for DR1 data — [arXiv:2611.17960](https://arxiv.org/abs/2611.17960)
- Reference-sample purity of 85% at SPE_Z_PROB > 0.99 in COSMOS, with interloper quantification described as tentative (search snippet; exact wording unverified) — [arXiv:2611.16546](https://arxiv.org/abs/2611.16546)

Simulations
- FastSpec/Bypass end-to-end (no contamination residuals): baseline P = 0.74, C = 0.45 at spe_z_prob > 0.97. Adding an SVM on Euclid I, Y, J, H photometry gives P = 0.83 at C = 0.45, or P = 0.78, C = 0.49 — [arXiv:2610.26990](https://arxiv.org/abs/2610.26990)
- Interloper fractions by redshift bin (same sims): noise 0.325-0.354 at z about 1 falling to 0.072 at z = 1.75; [O III] up to 0.122 (z = 1.35); [S III] up to 0.138 (z = 1.45) — [arXiv:2610.26990](https://arxiv.org/abs/2610.26990)
- Pixel-level sims: for flux >= 2e-16, 75% of redshifts are accurate without a cut and 97% with spe_z_prob >= 0.99, but the cut keeps only 29% of sources, discards about 63% of correctly measured galaxies and removes about 97% of interlopers — [arXiv:2606.24697](https://arxiv.org/abs/2606.24697)
- Success vs flux and size (pixel sims): about 2% at 1-1.4e-16, about 10% at 1.4-1.9e-16, about 100% at 10-20e-16 (R50 < 0.25 arcsec); for flux >= 2e-16 success drops from 55% to 37% going from R50 < 0.25 to 0.25-0.5 arcsec — [arXiv:2606.24697](https://arxiv.org/abs/2606.24697)

Other surveys (real data)
- WISP: assuming single lines are H-alpha is wrong about 30% of the time, usually [O III] 5007 (search snippet) — [arXiv:2404.04762](https://arxiv.org/abs/2404.04762)
- PASSAGE (NIRISS): single-line emitters are likely misidentified about 18% of the time versus photo-z (search snippet; source paper id not pinned down) — [arXiv:2602.03030](https://arxiv.org/abs/2602.03030)

### Inferences
- The probability flag buys purity at a steep completeness cost (keep 29%, lose 63% of good redshifts in sims). A better reliability estimator, not a better redshift fitter, is where most recoverable completeness sits.
- Photometry is the largest demonstrated lever and is used only after the fact: +9 points of purity at fixed completeness (simulation) and 75% to 98% correct (DR1 real data, at unstated completeness cost). No published Euclid result puts imaging and spectra into a joint model.
- Real-data success rates are measured against DESI, which is brighter and limited to z < 1.6, so quoted purities are likely optimistic for the faint end.

### Gaps
- No real-data curve of purity/completeness versus H-alpha flux or S/N exists in Q1 or DR1 papers read; completeness is only quantified in simulation.
- The completeness retained by the DR1 photo-z consistency cut was not found.
- Details of the DR1 "tailored selection" reaching 80% purity were not extracted.

## 4. Other systematics

### Takeaway
Euclid Q1 meets wavelength and resolution requirements for compact sources, but several systematics are simply unmodelled: persistence, ghosts/straylight, chromatic flat, orders other than 0 and 1. Source size measurably degrades both resolution and redshift success.

### Cited Findings
- Resolving power R about 500-700 for a 0.5 arcsec source (requirement R > 380); intrinsic sigma about 0.6 pixel plus a source-extent term of 0.710 pixel for 0.5 arcsec, added in quadrature — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- Redshift success falls from 55% to 37% between R50 < 0.25 arcsec and 0.25-0.5 arcsec at flux >= 2e-16 (simulation) — [arXiv:2606.24697](https://arxiv.org/abs/2606.24697)
- Wavelength: Mg I 1504 nm scatter about 0.5 pixel versus a 0.4 pixel (0.54 nm) requirement, attributed mostly to line identification errors; calibration on a planetary nebula gives 0.23 pixel. Dispersion-direction jitter of <~0.1 deg RMS in grism wheel position is not yet handled — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- [N II] blending with H-alpha at R about 500 biases redshift by about 2.5e-4 (simulation) — [arXiv:2606.24697](https://arxiv.org/abs/2606.24697)
- Background: one constant per detector (mode of source-free pixels); no ghost or straylight model. Zodiacal level is about 1000 e- per 550 s exposure; an H_E = 21.5 source gives about 10 counts/pixel on a background of about 800 — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- Persistence flagging was not implemented in Q1; some high-S/N sources may be spurious — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- Flat field treated as achromatic; 3-5% QE steps at detector artefacts are corrected; vignetting of about 10% at edges of tilted grisms corrected as achromatic — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- Flux: versus 2MASS J (12-17 mag) median offset -0.01 mag, scatter 0.04; formal flux requirements were not evaluated in Q1; a software error over-flagged the blue end — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- Variance is resampled, not propagated, through the 16-pixel resampling kernel (correlated noise ignored) — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- JWST: pipelines are best suited to sparse fields; crowded-field trace mapping remains an open problem — [NIRCam WFSS known issues](https://jwst-docs.stsci.edu/known-issues-with-jwst-data/nircam-known-issues/nircam-wfss-known-issues); [arXiv:2609.23148](https://arxiv.org/abs/2609.23148)
- CSST authors argue that mixing of morphology with dispersion complicates wavelength calibration and degrades 1D extraction — [Zhou et al. 2026, arXiv:2605.16762](https://arxiv.org/abs/2605.16762)

### Inferences
- With a 10:800 signal-to-background ratio per pixel at H_E = 21.5, a constant-per-detector background and unmodelled straylight are plausible sources of the false "noise" lines that dominate interlopers.
- Morphological broadening is deterministic given the direct image, so image-conditioned models should recover part of the size-dependent success loss.

### Gaps
- No quantified persistence, ghost or straylight false-line rates on real Euclid data were found.
- DR1 status of each Q1 limitation (persistence masking, optimal extraction, zeroth-order model) is unverified.

## 5. Machine-learning approaches applied to slitless data

### Takeaway
ML on slitless data is so far almost entirely (a) catalogue-level classifiers for line identity or redshift reliability and (b) CSST redshift CNNs trained and tested on simulations. Pixel-level learned decontamination exists only as a 2026 JWST workshop prototype, and no foundation-model or joint image-plus-spectrogram approach for Euclid was found.

### Cited Findings
- WISP single-line identification, supervised ML: about 82.6% accuracy on real lines (real HST data; search snippet) — [Baronchelli et al. 2020, arXiv:2006.12613](https://arxiv.org/abs/2006.12613)
- WISP unsupervised (UMLAUT): 83.2% correct, 84.4% combined with the supervised method (real data; search snippet) — [Baronchelli et al. 2021, arXiv:2111.01807](https://arxiv.org/abs/2111.01807)
- Euclid colour classifier (SVM on I, Y, J, H): purity 0.74 to 0.83 at completeness 0.45 (simulation) — [arXiv:2610.26990](https://arxiv.org/abs/2610.26990)
- Euclid photometric emission-line target selection: six classifiers compared, best are a dense network or SVM (search snippet) — [Cagliari et al. 2024, arXiv:2403.08726](https://arxiv.org/abs/2403.08726)
- Euclid SPE ML reliability flag trained on EL-COSMOS sims is not optimal on DR1 real data (sim-to-real gap) — [arXiv:2611.17960](https://arxiv.org/abs/2611.17960)
- CSST Bayesian CNN on 1D slitless spectra (transfer learning; trained on DESI EDR/BOSS-based sims): meets sigma_NMAD < 0.005 (simulation; search snippet) — [Zhou et al. 2024, arXiv:2407.13991](https://arxiv.org/abs/2407.13991)
- CSST redshifts directly from 2D slitless images with a Bayesian CNN (MC dropout), skipping 1D extraction: sigma_NMAD = 0.0104 for SNR >= 1 and 0.0047 / 0.0037 / 0.0024 for SNR > 3 / 5 / 10; spatial augmentation gives resilience to wavelength calibration errors. Simulation only; no quantitative comparison with 1D methods — [Zhou et al. 2026, arXiv:2605.16762](https://arxiv.org/abs/2605.16762)
- CSST interloper filter (XGBoost on photometry plus spectral diagnostics): from a parent sample with about 43% accurate redshifts, retains 42.3% with 96.6% accuracy and 0.13% outliers; removing photometry raises outliers about 6.3x, removing spectral diagnostics about 3.5x (simulation, about 62 M galaxies) — [Peng et al. 2026, arXiv:2601.03883](https://arxiv.org/abs/2601.03883)
- Neural spectral deblender (Zuo; JWST, trained on about 3,900 MIRAGE + grizli scenes): shape fidelity 0.95-0.99, emission lines preserved, continuum recovered at 10-25x neighbour contrast; fails for same-row blends at sub-pixel offsets, so separation and not contrast is the bottleneck (simulation; workshop summary) — [arXiv:2609.23148](https://arxiv.org/abs/2609.23148)
- Other items from the 2026 WFSS review: SpecPT transformer pretrained on DESI adapted for reconstruction and redshifts (no numbers); ML plus template fitting "significantly" improves Euclid quasar redshifts (no numbers); physics-informed super-resolution from R about 100 to about 1000 trained on NIRSpec prism/grating pairs — [arXiv:2609.23148](https://arxiv.org/abs/2609.23148); [arXiv:2603.18357](https://arxiv.org/abs/2603.18357)
- Inpainting-based generative continuum removal for Euclid 2D spectral images, producing emission-line maps consistent with baseline while suppressing spurious background (thesis; search snippet) — [Politecnico di Milano thesis](https://www.politesi.polimi.it/handle/10589/243677)
- Review recommendations for ML: shared benchmarks and blinded data challenges, realistic scene-level simulations, calibrated uncertainties, cross-instrument validation, physics-informed models — [arXiv:2609.23148](https://arxiv.org/abs/2609.23148)

### Inferences
- Ablation evidence from two independent simulations (Euclid SVM, CSST XGBoost) agrees that photometry is the strongest single addition for interloper rejection.
- The Euclid ML reliability flag's degradation on real data is direct evidence that simulation-trained models need real-data training or adaptation; DESI overlap and the deep fields are the available labels.
- No work found trains on real Euclid 2D spectrograms jointly with imaging, and no learned contamination removal has been validated on real data from any mission.

### Gaps
- No ML emission-line finder operating on 2D grism data for WISP or 3D-HST was found (WISP detection is wavelet-based plus visual inspection).
- No Roman-specific ML redshift or decontamination paper was found.
- Zuo's deblender and SpecPT were seen only through workshop summaries; primary papers not located.
- Outlier fractions for the CSST 2D CNN are not reported in the abstract.

## 6. Problems explicitly listed as open in Euclid, Roman and CSST papers

### Takeaway
The Euclid papers themselves name decontamination, zeroth-order modelling, persistence/straylight, optimal extraction, the over-strong H-alpha prior, star/QSO/galaxy classification and reliability estimation as unfinished. The community review adds benchmarking, scalable numerical methods and learned deblending.

### Cited Findings
- SIR Q1 planned for DR1: improved focal-plane metrology, chromatic PSF models, optimal extraction with PSF-matched thumbnails, visibility-mask integration. Longer term: persistence correction, ghost and straylight masking, better background, a dedicated zeroth-order model, grism-wheel jitter, decontamination of -1 and +2 orders, ubercal flux calibration, advanced decontamination and forward modelling for selected targets — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- SIR Q1 urges users to validate spectra before science use because combined spectra with missing dithers are common — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- SPE Q1: star and quasar redshifts should not be trusted; single quasar template; H-alpha prior misidentifications; SIR artefacts in input; completeness unmeasured — [arXiv:2503.15308](https://arxiv.org/abs/2503.15308)
- SPE DR1: H-alpha prior tuned on Q1 is probably too strong and will be retuned for DR2; chi-squared treatment biases toward the galaxy class; poor performance for low-z and quiescent galaxies; stellar templates external. DR2 plans four separate models (cosmology emission-line, stars, QSO, galaxy with physical continuum and no H-alpha prior) — [arXiv:2611.17960](https://arxiv.org/abs/2611.17960)
- Same-redshift cross-contamination needs a dedicated mitigation strategy; effect of clustered contaminants on cosmology is untested — [arXiv:2606.24697](https://arxiv.org/abs/2606.24697)
- The fast simulation used for clustering forecasts assumes perfect decontamination and no persistence or cosmic rays; revisiting with DR1 data is planned — [arXiv:2610.26990](https://arxiv.org/abs/2610.26990)
- Community-level open problems: benchmarks and fair pipeline comparison for Roman, crowded-field trace mapping, physics-informed ML deblending, multi-orientation 3D flux-cube reconstruction, host subtraction for Roman SN spectra, sub-pixel same-row blends, single-line emitter identification (POPPIES) — [arXiv:2609.23148](https://arxiv.org/abs/2609.23148)
- Roman: continuum-based redshifts for quiescent galaxies reach >= 50% recovery only for F158 < 20.2 mag in the reference HLSS (simulation; search snippet) — [Guo et al., arXiv:2411.08035](https://arxiv.org/abs/2411.08035)
- CSST: interloper purity-completeness trade-off and wavelength calibration entangled with morphology are the stated motivations for ML work — [arXiv:2601.03883](https://arxiv.org/abs/2601.03883); [arXiv:2605.16762](https://arxiv.org/abs/2605.16762)

### Inferences
- The open items cluster into three addressable groups: (1) contaminant spectral modelling including lines and non-first orders, (2) false-line rejection and reliability calibration on real data, (3) joint use of imaging and spectra. All three are places where a model conditioned on multi-band imaging could add information the current pipeline discards.

### Gaps
- A DR1 SIR pipeline paper and the Euclid DR1 release notes were not located or read; DR1 status of SIR open items is unknown.
- Roman official pipeline open-issue lists were not found in primary form.
