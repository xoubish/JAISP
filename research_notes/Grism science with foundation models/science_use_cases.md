# Science use cases of slitless (grism) spectroscopy, as of Dec 2026

Conventions used below:
- **[RESULT]** = measured on real data in the cited paper. **[FORECAST]** = simulation / survey-design expectation.
- **[abstract]** = taken from the arXiv abstract page; **[full text]** = taken from the paper's HTML body; **[snippet]** = taken only from a search-result excerpt and not opened (lower confidence).
- Items I could only recall and did not re-verify this session are confined to the "Gaps" subsections and labelled "unverified lead".
- Literature only; no archive was queried.

## 1. What are the main science use cases?

### Takeaway
The published return of slitless spectroscopy is dominated by (a) single-line emission-line redshifts for large-scale structure and overdensities, (b) emission-line demographics (luminosity functions, SFR, metallicity, dust) usually via stacks, and (c) spatially resolved line maps, with a long tail of quasars, cool dwarfs, lensed arcs and passive-galaxy continuum work. For Euclid specifically, the 2025-2026 output is mostly pipeline/performance papers plus first demonstrations (quasars, ultracool dwarfs, lensed arcs, line maps, stacks); I found no published Euclid H-alpha BAO/clustering measurement yet.

### Cited Findings

**(a) Emission-line redshifts for clustering / BAO (Euclid H-alpha)**
- [RESULT, full text] Euclid DR1 red grism covers 1206-1892 nm at R~500 and targets H-alpha emitters at 0.84 <= z <= 1.88 for galaxy clustering; spectra are extracted for every object with H_E < 23.5 over the three Deep Fields plus ~1900 deg2 of the Wide Survey — [Euclid DR1 SPE performance, Le Brun et al., arXiv:2611.17960](https://arxiv.org/abs/2611.17960)
- [RESULT, full text] DR1 contains >160 million redshift entries in the Wide Survey and 7.0 million in the Deep Fields (2.7 million in EDF-N); the galaxy "high-quality sample" is 974,487 Wide sources (~140,000 per visit), 29,394 with DESI counterparts; the Deep-field reference sample has 236,740 objects reaching z = 4.07 — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [RESULT, full text] DR1 redshift precision: scatter sigma(dz/(1+z)) = 0.0003 in the Deep Fields vs 0.0008 in Q1; median relative error ~1e-5, 1-sigma dispersion 0.4e-3 — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [RESULT, abstract] Q1: 89% redshift success rate in 0.9 < z < 1.8 with tuned quality cuts; bias < 3e-5 and precision ~1e-3 in (z_SPE - z_DESI)/(1+z_DESI); Q1 covered objects with H_E < 22.5 — [Euclid Q1 VII, Le Brun et al., arXiv:2503.15308](https://arxiv.org/abs/2503.15308)
- [RESULT, abstract] Q1 SIR pipeline produced ~3 million validated red-grism spectra (another Q1 paper quotes 4.3 million extracted NISP spectra) — [Copin et al., arXiv:2503.15307](https://arxiv.org/abs/2503.15307); [Dominguez-Tagle et al., arXiv:2503.22442](https://arxiv.org/abs/2503.22442)
- [FORECAST, snippet] Pre-DR1 clustering work is forecast/systematics based: effect of redshift errors on DR1 clustering from synthetic catalogues ([arXiv:2505.04688](https://arxiv.org/abs/2505.04688)); angular systematics in the spectroscopic sample ([arXiv:2511.20856](https://arxiv.org/abs/2511.20856)); pixel-level simulation of cross-contamination impact on redshifts ([arXiv:2606.24697](https://arxiv.org/abs/2606.24697))
- [FORECAST, snippet] Roman reference High Latitude Spectroscopic Survey: ~10 million H-alpha galaxies at z~1-2 and ~2 million [OIII] galaxies at z~2-3 — [Wang et al. 2021, arXiv:2110.01829](https://arxiv.org/abs/2110.01829); a later mock paper quotes 14.2 M H-alpha and 3.6 M [OIII] redshifts — [arXiv:2512.25040](https://arxiv.org/abs/2512.25040). Roman grism 1.0-1.93 um; reference depth 1e-16 erg/s/cm2 at 6.5 sigma — [arXiv:2109.12216](https://arxiv.org/abs/2109.12216); [arXiv:2512.09993](https://arxiv.org/abs/2512.09993)

**(b) Line ratios, star formation, metallicity, dust**
- [RESULT, snippet/abstract] 3D-HST (248 orbits, WFC3 G141, five CANDELS fields): redshifts and line strengths for 22,548 unique objects to JH <= 24 (79,609 to JH <= 26); sigma_z ~ 0.003(1+z); 3-sigma point-source line-flux limit 2.1e-17 erg/s/cm2 (preprint: 1.5e-17) — [Momcheva et al. 2016, arXiv:1510.02106](https://arxiv.org/abs/1510.02106); survey design: 5-sigma continuum depth ~23 mag — [Brammer et al. 2012, arXiv:1204.2829](https://arxiv.org/abs/1204.2829)
- [RESULT, snippet] CLEAR (130 orbits, WFC3 G102, 12 pointings in GOODS): line fluxes and redshifts for 6048 galaxies at 0.2 < z < 3 — [Simons et al. 2023, arXiv:2303.09570](https://arxiv.org/abs/2303.09570)
- [RESULT, snippet] WISP 2024 release: ~230,000 photometric sources and ~8,000 emission-line sources (pure-parallel blind survey) — [arXiv:2404.04762](https://arxiv.org/abs/2404.04762)
- [RESULT, snippet] 3D-HST-based H-alpha/[OIII] luminosity functions at 1.16 < z < 1.90 confirm earlier Euclid count predictions and suggest more [OIII] galaxies for Roman than previously assumed — [arXiv:2211.16650](https://arxiv.org/abs/2211.16650)
- [RESULT, abstract] Euclid DR1 blue grism: mass-metallicity relation rebuilt for 885 galaxies at 0.4 < z < 0.9 after deblending H-alpha/[NII] with 2D line maps; agrees with the relation from 1D measurements — [arXiv:2611.16504](https://arxiv.org/abs/2611.16504)
- [RESULT, snippet] JWST NIRISS (NGDEEP): integrated mass-metallicity and fundamental metallicity relation for dwarf galaxies at cosmic noon — [arXiv:2605.20810](https://arxiv.org/abs/2605.20810)
- [RESULT, snippet] FRESCO+CONGRESS blind search: 1,013 H-alpha emitters at 3.7 < z < 6.7 in GOODS, used for H-alpha luminosity functions at z~4-6.5 — [Covelo-Paz et al., arXiv:2409.17241](https://arxiv.org/abs/2409.17241)

**(c) Spatially resolved emission-line maps**
- [RESULT, abstract] 3D-HST H-alpha maps of 2676 star-forming galaxies at z~1 at ~1 kpc resolution; stacks reach 1e-18 erg/s/cm2/arcsec2 and trace gas to >10 kpc; r(Ha) = 1.5 (M*/1e10)^0.23 kpc, r(Ha)/r(stars) = 1.1 (M/1e10)^0.054 (inside-out growth) — [Nelson et al. 2016, arXiv:1507.03999](https://arxiv.org/abs/1507.03999)
- [RESULT, abstract] Euclid DR1 NISP emission-line maps from blue-grism PV exposures of COSMOS (Nov 2023), behaving like narrow-band images at 0.4 < z < 0.9: star-forming clumps, radial SF profiles, internal velocity gradients, H-alpha/[NII] deblending, redshift checks; stacked H-alpha profiles of 2,634 galaxies in four Y_E size bins give mean R50(Ha)/R50(Y_E) = 1.15 — [arXiv:2611.16504](https://arxiv.org/abs/2611.16504). [snippet] PSF radius ~1.4-2.3 kpc over 0.4 < z < 1.8.
- [RESULT, snippet] JWST NIRISS resolved metallicity: 8 galaxies (4 PASSAGE, 4 GLASS-JWST) at z~2-3 with mostly flat/slightly positive gradients; [SII] maps from NIRISS WFSS judged unreliable — [arXiv:2508.05335](https://arxiv.org/abs/2508.05335); PASSAGE gradients for 17 galaxies in pairs — [arXiv:2610.41557](https://arxiv.org/abs/2610.41557); GLASS-JWST z~3.06 dwarf with steep positive gradient 0.165 +/- 0.023 dex/kpc — [Wang et al. 2022, arXiv:2207.13113](https://arxiv.org/abs/2207.13113)
- [RESULT, snippet] CLEAR spatially resolved lines and AGN at 0.6 < z < 1.3 — [arXiv:2207.11265](https://arxiv.org/abs/2207.11265)
- [RESULT, abstract] FRESCO early results include resolved Pa-alpha maps at z~1.4 — [Oesch et al. 2023, arXiv:2304.02026](https://arxiv.org/abs/2304.02026)

**(d) Continuum / 4000 A break science for passive galaxies**
- [RESULT, snippet] 3D-HST: median stack of 171 photometrically quiescent galaxies at 1.4 < z < 2.2 reveals H-beta, G-band, Mg I, Na I and yields ages — [Whitaker et al. 2013, arXiv:1305.1943](https://arxiv.org/abs/1305.1943); stacked ages of massive galaxies at 0.5 < z < 2.0 by mass and type — [Fumagalli et al. 2016, arXiv:1603.02689](https://arxiv.org/abs/1603.02689)
- [RESULT, snippet] FIGS (160 orbits G102, 4 fields at 40-orbit depth): spectrophotometric redshifts for ~6000 galaxies used to find overdensities of faint galaxies — [arXiv:1802.02239](https://arxiv.org/abs/1802.02239); [FIGS description, arXiv:1706.02669](https://arxiv.org/abs/1706.02669)
- [RESULT, full text] Euclid DR1: Lick indices and D4000 are only measured where continuum S/N over 1350-1750 nm exceeds 10; quiescent and low-z (z < 0.84) galaxies lack strong lines and the galaxy model performs poorly on them — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [RESULT, abstract] Euclid Q1 quenching study (0.2 < z < 3.0) relies on stacked Euclid and DESI spectra of quiescent / recently quenched galaxies with external redshifts — [Mao et al., arXiv:2610.08999](https://arxiv.org/abs/2610.08999)

**(e) High-z line emitters, overdensities, protoclusters**
- [RESULT, abstract] EIGER: 117 [OIII]-selected galaxies at 5.33 < z < 6.93 in one 6.5 x 3.4 arcmin2 quasar field (NIRCam 3.5 um WFSS); three overdensities; galaxy-IGM transmission cross-correlation peaks at ~5 cMpc (direct evidence for local reionisation) — [Kashino et al. 2023, arXiv:2211.08254](https://arxiv.org/abs/2211.08254)
- [RESULT, snippet] ASPIRE (quasar J0305-3150, z~6.6): 124 line emitters in a 35 arcmin2 mosaic; 53 at 6.5 < z < 6.8 spanning 10 cMpc; overdensity 12.5 +/- 2.6 in 2500 cMpc3 — [arXiv:2410.03826](https://arxiv.org/abs/2410.03826)
- [RESULT, abstract] FRESCO: 53.8 h, 124 arcmin2 (2 x 62) in GOODS-N/S, ~2 h F444W grism, R~1600, 3.8-5.0 um; H-alpha at z~5-6.5, [OIII]+H-beta at z~7-9, Pa-alpha/beta at z~1-3; early results include broad-line AGN at z > 4 — [Oesch et al. 2023, arXiv:2304.02026](https://arxiv.org/abs/2304.02026); census of H-beta+[OIII] emitters — [Meyer et al., arXiv:2405.05111](https://arxiv.org/abs/2405.05111)
- [RESULT, snippet] FRESCO+CONGRESS: overdensity of 97 H-alpha emitters at z~4.4 in GOODS-N; separate arcminute-scale z = 5.4 overdensity with 43 members — [arXiv:2409.17241](https://arxiv.org/abs/2409.17241)
- [RESULT, snippet] CONGRESS F356W selects [OIII] at z~5.2-7.0 and H-alpha at z~3.7-5.1; FRESCO F444W selects [OIII] at z~6.6-9.0, H-alpha at z~4.8-6.6; used for Ly-alpha visibility in overdensities (preprint) — [arXiv:2608.19311](https://arxiv.org/abs/2608.19311)
- [RESULT, snippet] FIGS: first simultaneous detection of Ly-alpha emission and Lyman break in a z = 7.51 galaxy from HST grism — [arXiv:1605.06519](https://arxiv.org/abs/1605.06519)
- [RESULT, abstract] Euclid Q1: 65 [NeV]3426 candidates at z = 2.48-3.88 found in NISP red-grism spectra (highly ionised lines, AGN tracer) — [Vergani et al., arXiv:2511.03025](https://arxiv.org/abs/2511.03025)

**(f) Quasars / AGN**
- [RESULT, abstract] Euclid Q1 quasar spectral fitting: 5,489 QSOs with H_E <= 22.5, 5,387 fitted, only 45% free of problematic artefacts; 0.01 <= z <= 4.8; median slope alpha_lambda = -1.17; single-epoch black-hole masses for 1,213 sources (HeI 10830, Pa-beta, H-alpha, H-beta, MgII); mean log M_BH = 8.7, mean Eddington ratio 0.34 — [Calhau et al., arXiv:2609.20947](https://arxiv.org/abs/2609.20947). [snippet] companion paper 1 covers identification and redshifts of ~3500 bright quasars (id not retrieved).
- [RESULT, full text] DR1 adds a "QSO mode" for broad H-alpha (velocity dispersion > 1500 km/s, 80 nm fit window); QSO classification agrees with DESI at 88.2% (Wide) / 95.5% (Deep), but completeness is very low: no more than ~5% of DESI quasars are classified QSO, most leak into the galaxy class; the QSO class also collects strong-continuum galaxies — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [FORECAST, snippet] Pre-launch NISP AGN simulations: single Gaussian recovers >85% of H-alpha+[NII]; median error on broad H-alpha luminosity ~55%; robust redshifts at 0.89 < z < 1.83 — [Euclid prep. XXXVIII, arXiv:2311.12096](https://arxiv.org/abs/2311.12096)
- [FORECAST, snippet] z > 8 quasar detection in wide NIR slitless surveys — [arXiv:1109.0574](https://arxiv.org/abs/1109.0574)

**(g) Stars, brown dwarfs, ultracool dwarfs**
- [RESULT, snippet] Euclid Q1 Deep Fields: NISP R~450 is enough to assign spectral types from standard templates; almost half of the Zhang et al. photometric UCD candidates confirmed, >= 11 new late-L/T dwarfs, 100 more candidates from a second photometric selection confirmed — [Dominguez-Tagle et al., arXiv:2503.22442](https://arxiv.org/abs/2503.22442); 33 new UCDs (M7-T1) in EDF-N — [Mohandasan et al., arXiv:2503.22559](https://arxiv.org/abs/2503.22559); photometric companion search — [arXiv:2503.22497](https://arxiv.org/abs/2503.22497)
- [RESULT, full text] DR1 pipeline caveat: stars fainter than H_E = 19 (Wide, EDF-F) or ~19.5 (EDF-N/Deep) get no stellar solution; of DESI stars, 35,082 were classified as galaxies vs 21,997 as stars; star templates are external, Euclid-based ones planned for DR2 — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)

**(h) Clusters and lensed sources**
- [RESULT, abstract] Euclid DR1 proof of concept: NISP redshifts and reconstructed emission-line images for four extended lensed sources: giant arcs in SPT-CLJ0411-4819 (z_d = 0.424) and Abell 2280 (z_d = 0.326), a quadruply imaged AGN candidate (z_d = 0.68), a galaxy-scale Einstein ring (z_d = 0.235) — [arXiv:2611.15891](https://arxiv.org/abs/2611.15891)
- [RESULT, snippet; title not verified] 461 Euclid Q1 strong-lens redshifts from NISP grism data — [arXiv:2604.02726](https://arxiv.org/abs/2604.02726)
- [RESULT, snippet] GLASS (HST): grism spectroscopy of 10 massive clusters; 1-sigma line sensitivity ~4-5e-18 erg/s/cm2 for clean compact sources; parallel ACS G800L catalogue of 22,755 objects — [Treu et al. 2015, arXiv:1509.00475](https://arxiv.org/abs/1509.00475)

**(i) Transients / supernovae**
- [FORECAST, snippet] Roman grism for SN Ia host redshifts: 50% recovery at H = 20.61, 90% at H = 19.27; prism has ~3 mag sensitivity advantage and is the default for transients; recommendation that 20% of High-Latitude Time-Domain Survey time go to prism — [Chen et al., arXiv:2512.09993](https://arxiv.org/abs/2512.09993)
- [FORECAST, snippet] Roman prism SN spectra recoverable to 25th mag (F184) at z = 1.1 in simulations; host contamination handled by subtracting a reconstructed host scene — [arXiv:2601.05233](https://arxiv.org/abs/2601.05233) (attribution of this id to the specific study is from a search snippet; verify)
- [Workshop summary, abstract] Aug 2026 STScI WFSS workshop lists transients as one of three areas where WFSS "could strongly advance" science, i.e. still prospective — [Petric et al., arXiv:2609.23148](https://arxiv.org/abs/2609.23148)

**(j) Serendipitous / blind discovery**
- [RESULT, abstract/snippet] Blind line searches are the core JWST WFSS mode: FRESCO, EIGER, ASPIRE and CONGRESS samples above are all selected by line detection with no spectroscopic pre-selection — [arXiv:2304.02026](https://arxiv.org/abs/2304.02026); [arXiv:2211.08254](https://arxiv.org/abs/2211.08254); [arXiv:2409.17241](https://arxiv.org/abs/2409.17241)
- [RESULT, snippet] WISP pure-parallel fields: ~8,000 blind emission-line sources — [arXiv:2404.04762](https://arxiv.org/abs/2404.04762)

**(k) SPHEREx (low-resolution all-sky spectrophotometry, not a grism)**
- [RESULT/mission, snippet] 102 bands over 0.75-5.0 um, R = 35-130; 5-sigma depth 19.5-19.9 AB (0.75-3.8 um, R~40) and 17.8-18.8 AB (3.8-5.0 um, R~120); first all-sky mosaic completed Dec 2025; goals are an all-sky galaxy redshift survey and Galactic ice absorption mapping — [SPHEREx mission paper, arXiv:2511.02985](https://arxiv.org/abs/2511.02985); [NASA/JPL release](https://jpl.nasa.gov/news/nasas-spherex-observatory-completes-first-cosmic-map-like-no-other)
- [FORECAST, snippet] SPHEREx vs 7DS redshift forecast — [arXiv:2512.24537](https://arxiv.org/abs/2512.24537)

### Inferences
- Use cases split cleanly by what the spectrum must contain: one strong line (clustering, overdensities, luminosity functions), two or more lines (metallicity, dust, AGN diagnostics), broad lines or strong continuum (quasars, cool dwarfs, passive galaxies), or the 2D spectrum itself (line maps, arcs). Euclid Wide is solidly in the first regime only.
- Everything Euclid has published beyond redshift performance is at "first demonstration" scale (4 arcs, 65 [NeV] candidates, ~1e2 UCDs, 885 metallicities, ~5e3 quasars) compared with >1.6e8 extracted spectra. The volume of unexploited spectra is the main opportunity.
- JWST NIRCam WFSS (R~1600, few-arcmin fields) has become the reference for blind high-z overdensity work; Euclid's analogue is area, not depth.

### Gaps
- No published Euclid DR1 H-alpha clustering/BAO measurement was found; only forecasts and systematics papers. The DR1 overview states the spectroscopic selection function is not yet derived.
- No Euclid Q1/DR1 paper found on Balmer decrements, the star-forming main sequence from NISP H-alpha, protoclusters traced by NISP H-alpha emitters, or NISP spectra of little red dots (the Q1 LRD paper [arXiv:2503.15323](https://arxiv.org/abs/2503.15323) was not opened; unknown whether it uses spectra).
- Unverified leads (recalled, not re-checked this session): 3D-HST Balmer-decrement stacks (Nelson et al. 2016, ApJL, thought to be arXiv:1511.04443); Euclid H-alpha number-count models (Pozzetti et al. 2016, thought to be arXiv:1603.01453); EIGER broad-line H-alpha "little red dot" AGN (Matthee et al. 2024, thought to be arXiv:2306.05448); NGDEEP survey paper (Bagley et al., thought to be arXiv:2302.05466); HST grism SN Ia classification in CANDELS/CLASH. Check ids before citing.
- No results found on HST or JWST grism spectroscopy of supernovae/transients as established results; all transient material found is Roman forecast.
- SPHEREx: no galaxy-redshift science results paper found, only mission/calibration papers and press releases.
- Q1 quasar paper 1 (identification, ~3500 quasars) id not retrieved.

## 2. What does Euclid NISP grism spectroscopy deliver, and what are its stated limits?

### Takeaway
NISP delivers R~450-500 red-grism (1206-1892 nm) spectra of every H_E < 23.5 source, with a nominal Wide line-flux limit of 2e-16 erg/s/cm2; redshifts are excellent (sigma ~ 3e-4 to 1e-3) when a real line is present, but most spectra have one feature or none, and spectroscopy-only purity in the cosmology range only reaches ~75-80% after tailored cuts. Deep fields add repeated passes (10-11 in EDF-N/S at DR1), the blue grism and a reference sample used to calibrate the Wide selection.

### Cited Findings
- [RESULT, full text] Line-flux limits: nominal Wide limit 2e-16 erg/s/cm2; the DR1 cosmology sample uses F(H-alpha) > 1.5e-16 with completeness quoted at 2e-16 — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [RESULT, full text] Scale: >170 million validated red+blue spectra in DR1; 30,764 NISP spectroscopic raw frames (17,231 Wide); NISP Wide area ~1975 deg2; extraction to H_E < 23.5, about one magnitude deeper than Q1 (H_E < 22.5) — [Euclid DR1 overview, arXiv:2611.16510](https://arxiv.org/html/2611.16510)
- [RESULT, abstract] "Most spectra show only one spectral feature or none" (Q1); selection on redshift probability is required to avoid spurious detections — [arXiv:2503.15308](https://arxiv.org/abs/2503.15308)
- [RESULT, full text] DR1 overview warns many spectra have no measurable features but still carry a catalogue redshift; users must apply reliability flags — [arXiv:2611.16510](https://arxiv.org/html/2611.16510)
- [RESULT, snippet] SPE applies a prior favouring solutions with H-alpha in band: more completeness, less purity; spe_zprob < 0.99 is unreliable; H_E < 22.5 cut raises purity — [arXiv:2503.15308](https://www.arxiv.org/pdf/2503.15308); [arXiv:2511.20856](https://arxiv.org/abs/2511.20856)
- [RESULT, full text] DR1 redshift correctness vs DESI in EDF-N (|dz| < 0.003): ~75% in the clustering sample with spectroscopy alone, up to 98% when combined with photometric redshifts; ~42% at z < 0.1; 40-60% at 0.1 < z < 0.84 (Q1: <~10%); <~3% above z = 1.88 vs DESI (64% vs the Deep reference at prob 0.99). Wide purity reaches the required 80% in the cosmological interval after tailored selection — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [RESULT, full text] Visual inspection of 4,000 EDF-N objects (drawn from 76,002 passing criteria): Secure 30%, Reliable 50.9%, Marginal 17.4%, Uncertain 1.3%; ~80% of cosmological-sample redshifts correct provided a line above 1.5e-16 is detected; high-quality sample agrees with DESI at 98.5% (98.9% with probability+reliability estimators) — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [RESULT, full text] Failure modes: noise peaks taken as H-alpha (pile up at 0.84-1.88 because of the prior); line interlopers [OIII] (~12x fewer than the correct peak) and [SIII]9532 (~44x fewer) read as H-alpha; also HeI, Pa-beta, H-beta, [OII]; [OII] at z > 2.6 mistaken for H-alpha when [OIII] is out of band; the H-alpha prior may be too strong — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [RESULT, full text] Flux validation: Wide vs Deep H-alpha fluxes (above 2e-16) differ by median -2% (+19/-26 percentile range); Wide vs FMOS median 7% (+43/-28); direct-integration fluxes ~15% above Gaussian-fit fluxes in DR1 (fix in DR2); secondary lines stored only at amplitude-over-noise > 2.5; doublet ratios fixed; Wide errors are sqrt(17/4) times Deep errors (17 vs 4 observations) — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [RESULT, full text] Quality thresholds: > 300 valid pixels and > 3 dithers (Wide), 800 pixels and 12 dithers (Deep); spectra need > 100 valid pixels for a redshift attempt — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [RESULT, full text] Deep fields at DR1: EDF-N 7 complete red + 3 blue visits (overview: 11 visits), EDF-S 10 red visits, EDF-F 1 visit per grism (overview: 2 visits); each pass has single-Wide depth; Q1 had one red visit. End-of-survey plan: 25 blue and 15 red visits (effective exposure ratio ~25:15) — [arXiv:2611.17960](https://arxiv.org/html/2611.17960); [arXiv:2611.16510](https://arxiv.org/html/2611.16510)
- [RESULT, full text] Blue grism: H-alpha enters the blue grism at z = 0.41; Deep measurements combine blue and red, averaging overlapping lines; EDF-N dual-grism data provide the high-purity sample for deriving the Wide selection function; blue-grism data are not yet corrected for ice-induced wavelength-dependent throughput loss — [arXiv:2611.17960](https://arxiv.org/html/2611.17960); [arXiv:2611.16510](https://arxiv.org/html/2611.16510)
- [RESULT, abstract] SIR processing: catalogue-driven extraction, detector corrections, cross-contamination subtraction from overlapping sources, self-contamination minimisation; wavelength accuracy and resolving power "within requirements" — [arXiv:2503.15307](https://arxiv.org/abs/2503.15307)
- [RESULT, full text] Classification agreement with DESI: Wide galaxies 64.6% without an extent cut, 98.2% with it; Deep galaxies 78.6% / 98.4%; stars 98.6-99.7% — [arXiv:2611.17960](https://arxiv.org/html/2611.17960). Q1: ~80% for galaxies, < 60% for stars and quasars — [arXiv:2503.15308](https://www.arxiv.org/pdf/2503.15308)
- [RESULT, snippet] DR1 line-map H-alpha work reports PSF radius ~1.4-2.3 kpc over 0.4 < z < 1.8 — [arXiv:2611.16504](https://arxiv.org/abs/2611.16504)

### Inferences
- Rough yield: ~9.7e5 high-quality Wide galaxy redshifts out of >1.6e8 Wide catalogue entries is well under 1% of extracted spectra. This is my arithmetic from the two quoted numbers, not a figure stated by the collaboration, and the denominators may not be exactly comparable (entries vs unique objects).
- The jump from ~75% (spectroscopy only) to ~98% (with photo-z) correctness shows the image/photometric prior carries much of the line-identification information for single-line spectra.
- Deep-field value is threefold: sqrt(N) depth, multiple roll angles for decontamination, and the blue grism giving a second line (e.g. [OIII] with H-alpha) that turns single-line redshifts into secure ones.

### Gaps
- The "3.5 sigma" significance attached to the 2e-16 limit, the reference source size, the continuum sensitivity, and the end-of-mission Deep line-flux limit were not verified this session. Unverified lead: Mellier et al. overview ([arXiv:2405.13491](https://arxiv.org/abs/2405.13491)) is where I recall the limit being quoted as 2e-16 erg/s/cm2 at 3.5 sigma for a compact source at 1.6 um, with the Deep survey ~2 mag deeper; the search could not confirm it.
- No explicit published percentage for "spectra that are noise-dominated" or "sources with any detectable line" was found; only the qualitative statements above.
- Roll-angle / dispersion-direction details (four orientations per Wide pointing; many more in Deep) were not confirmed in fetched text.
- The DR1 overview fetch called the release "DR1-Foundation" and said the spectroscopic selection function is "expected with the full DR1"; I could not determine how DR1-Foundation relates to a later full DR1.
- DR1 SIR calibration paper (Fumana et al. 2026) and SIR processing paper (Scodeggio et al., in prep.) ids not retrieved.

## 3. Which use cases are limited by noise / few lines per object, and what was done with stacking?

### Takeaway
Anything needing more than one line per object (metallicity, dust, AGN diagnostics), weak or absent lines (passive galaxies, z < 0.84, z > 1.88), or clean continua (quasars, faint stars) is noise- or contamination-limited in Euclid Wide; published physical-property work in these regimes leans on stacks, external redshifts, or the 2D data rather than individual 1D spectra.

### Cited Findings
- [RESULT, full text] DR1 stacks (SpectraPyle) of visually graded Secure/Reliable/Marginal spectra recover [OII]3727, H-beta, [OIII]4960/5008, H-alpha+[NII], [SII], [NeIII]3869, HeI 5877, [OI], [ArIII]7138, [SIII]9069/9532; the weaker features are visible only in stacks, not in individual spectra — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [RESULT, full text] Class templates built by stacking Q1 spectra with external redshifts: 12,190 quiescent, 21,641 blue star-forming, 7,810 red star-forming galaxies, plus DESI-selected type-2 AGN — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [FORECAST, snippet] SpectraPyle stacking paper: stacking recovers H-alpha, H-beta, [OIII], [NII] below individual detection limits; derived SFR, dust attenuation and metallicity are biased below log M* ~ 9 — [Euclid prep. LXXXII, arXiv listing via Caltech](https://authors.library.caltech.edu/records/x5t7f-ewt52)
- [RESULT, abstract] Q1 quenching analysis uses stacked Euclid spectra of quiescent / recently quenched galaxies with known redshifts — [arXiv:2610.08999](https://arxiv.org/abs/2610.08999); [snippet] < 5% of the DESI-matched subsample are AGN/QSO.
- [RESULT, abstract] Quasars: only 45% of 5,387 fitted Q1 quasar spectra are free of problematic artefacts; black-hole masses for 1,213 of 5,489 — [arXiv:2609.20947](https://arxiv.org/abs/2609.20947)
- [RESULT, full text] Continuum indices (D4000, Lick) restricted to continuum S/N > 10; low-z and quiescent galaxies poorly served by the line-driven galaxy model — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [RESULT, abstract] H-alpha/[NII] is blended at NISP resolution; DR1 metallicities for 885 galaxies needed 2D line-map deblending — [arXiv:2611.16504](https://arxiv.org/abs/2611.16504)
- [RESULT, abstract/snippet] Stacking precedent from HST: 3D-HST H-alpha map stacks of 2676 galaxies ([arXiv:1507.03999](https://arxiv.org/abs/1507.03999)); 171-galaxy quiescent stack ([arXiv:1305.1943](https://arxiv.org/abs/1305.1943)); mass-binned age stacks ([arXiv:1603.02689](https://arxiv.org/abs/1603.02689))
- [RESULT, snippet] Even with JWST NIRISS, resolved-metallicity samples are tiny (8 and 17 galaxies) and some line maps ([SII]) are unreliable — [arXiv:2508.05335](https://arxiv.org/abs/2508.05335); [arXiv:2610.41557](https://arxiv.org/abs/2610.41557)

### Inferences
- Individual-spectrum science in Euclid Wide: redshifts of bright H-alpha emitters, bright quasars (H_E <~ 22.5), bright cool dwarfs, lensed arcs. Stack-dependent science: weak-line ratios (metallicity, ionisation, dust), quiescent-galaxy continuum/ages, type-2 AGN templates, radial H-alpha profiles.
- Stacks require redshifts first, which in the published work come from DESI/external sources or the high-quality subsample; that restricts stacked science to the bright, already-secure population. Per-object denoising or joint image+spectrum inference would attack exactly the population stacks cannot reach.
- Contamination, not just photon noise, is a stated limiter (55% of quasar fits affected by artefacts; DR1 pixel-level cross-contamination study).

### Gaps
- No published Euclid stacked Balmer-decrement or stacked metallicity result on real data was found (the SpectraPyle paper is a forecast).
- Stack sample sizes for the DR1 visual-grade stacks are not given in the text I read.
- I did not find a quantitative per-use-case S/N budget (e.g. fraction of H-alpha emitters with a second line detected at > 2.5 sigma).

## 4. Unique advantages of slitless spectroscopy and underexploited science

### Takeaway
The advantages are completeness (a spectrum of everything in the field, no target pre-selection), blind line discovery, and spatially resolved 2D information for free; the costs are overlap/contamination, high background and low resolution. As of the Aug 2026 STScI workshop the community itself names transients, resolved galaxy evolution, cosmic-web environment and rare populations as under-realised, and calls for forward modelling and physics-informed machine learning.

### Cited Findings
- [Workshop summary, abstract] STScI WFSS workshop (24-28 Aug 2026; 74 authors): WFSS could strongly advance transients, galaxy evolution (resolved and in the cosmic web) and rare populations; synergies between Euclid, Roman, Rubin-LSST, JWST WFSS and IFU data; "forward modeling and physics-informed machine learning" needed for spectral overlap, crowded fields and data volume; calls for science-ready products, cloud tools and pipeline benchmarking — [Petric et al., arXiv:2609.23148](https://arxiv.org/abs/2609.23148)
- [RESULT, snippet] 3D-HST design statement: spectra of all objects in the field to 5-sigma continuum ~23 mag, i.e. no pre-selection — [arXiv:1204.2829](https://arxiv.org/abs/1204.2829)
- [RESULT, full text] Euclid extracts a spectrum for every H_E < 23.5 catalogue source — [arXiv:2611.16510](https://arxiv.org/html/2611.16510)
- [RESULT, abstract] Slitless 2D spectra act as narrow-band line images: clumps, radial profiles, velocity gradients, line deblending in Euclid; arcs' line images reconstructed — [arXiv:2611.16504](https://arxiv.org/abs/2611.16504); [arXiv:2611.15891](https://arxiv.org/abs/2611.15891)
- [RESULT, abstract] Blind selection yields complete line-emitter samples around quasars for galaxy-IGM cross-correlation, not possible with pre-selected slits — [arXiv:2211.08254](https://arxiv.org/abs/2211.08254)
- [RESULT, full text] Underused Euclid regimes by the pipeline's own account: z < 0.84 and z > 1.88 redshifts, quiescent galaxies, stars fainter than H_E ~ 19-19.5, quasars (<= ~5% of DESI quasars recovered as QSO) — [arXiv:2611.17960](https://arxiv.org/html/2611.17960)
- [RESULT, abstract] The lensed-arc paper frames itself as a proof of concept scalable to the large Euclid lens sample — [arXiv:2611.15891](https://arxiv.org/abs/2611.15891)

### Inferences
- Underexploited areas, combining the workshop list with what is absent from the Euclid literature I found: (1) the >99% of extracted Wide spectra outside the high-quality sample; (2) per-object multi-line physics below the stacking threshold; (3) resolved line maps in the Wide survey (so far only COSMOS blue-grism PV data); (4) environment/protocluster work with NISP H-alpha emitters; (5) passive-galaxy continuum redshifts; (6) transients; (7) joint image+spectrum modelling for decontamination and line identification.
- The workshop's explicit call for forward modelling and physics-informed ML, and the 75% -> 98% gain when photo-z information is added to the redshift solution, both support a foundation-model approach that conditions spectra on multi-band imaging.

### Gaps
- Only the workshop abstract was read; the body may contain a more specific list of open problems and benchmarks.
- No dedicated peer-reviewed review article on slitless spectroscopy was found beyond this workshop summary.
- No quantitative comparison of slitless vs slit/fibre sensitivity (background penalty) was retrieved.
