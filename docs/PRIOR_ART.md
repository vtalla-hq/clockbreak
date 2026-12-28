# Prior art: ClockBreak

Checked 2026-12-26.

**Verdict: PASS, with a narrow claim.** I couldn't find another project or paper that measures how much several kinds of trained load-forecast model degrade after a real clock-law change, against a region that kept changing its clocks, and then compares ways to repair them by days of new data. Each ingredient on its own is well covered, so the claim has to be the combination.

Wording to use: "I couldn't find another project that does this; see docs/PRIOR_ART.md."

How each source was checked:

- **[full text]**: I extracted the full text and read or searched the relevant parts
- **[page]**: read through a page-summarising tool, or the repo README
- **[abstract]**: abstract or index page only
- **[unverified]**: seen only in search results or could not be opened

## Closest matches

### 1. Testing a load model against a real clock change

**Kellogg and Wolff, "Daylight Time and Energy: Evidence from an Australian Experiment" (Dec 2007 version)** [full text]
https://kelloggryan.com/Papers/KelloggWolff_DST.pdf

- Victoria started daylight time two months early in 2000. South Australia did not, and serves as the control.
- The authors rebuilt the California Energy Commission's hourly load regression, which predicts demand under a one-hour clock shift. They found it "systematically overstates energy savings in both the morning and evening".
- This is the nearest in spirit: a load model checked against a real clock-law event, with a control region.
- *What ClockBreak does that it doesn't:* scores day-ahead forecasts from LightGBM, neural and pretrained models, and tests how to repair them.

**Hill, Desobry, Garnsey and Chong, "The impact on energy consumption of daylight saving clock changes" (Energy Policy, 2010)** [abstract]
https://ideas.repec.org/a/eee/enepol/v38y2010i9p4955-4965.html

- Uses support vector regression, a load-forecasting method, to estimate British demand if daylight time were kept all winter.
- *What ClockBreak does that it doesn't:* tests against a winter that really happened under the new clock.

### 2. Clock time versus sun position as model inputs

**López, Valero, Sans and Senabre, "Use of Available Daylight to Improve Short-Term Load Forecasting Accuracy" (Energies, 2020)** [page]
https://mdpi.com/1996-1073/14/1/95

- Adds hours-to-sunrise and hours-to-sunset to the Spanish grid operator's forecasting model.
- In 2018 clock-change weeks, the autoregressive model's sunset error fell from 2.53% to 2.09%, and sunrise from 1.90% to 1.37%. The page summary says the neural network did not improve.
- This is the main overlap with Phase 2. Cite it, and expect that sun inputs may not help the neural models.
- *What ClockBreak does that it doesn't:* tests a permanent change instead of the usual twice-yearly one, across more model types, with a control region.

**Raman and Nair, "Forecasting Electricity Demand During Daylight-Saving Time Changes with Separate Models for Civil Time and Solar Time" (listed as 2023)** [abstract, plus text search of the PDF]
https://doi.org/10.68159/q866588014

- Sets out how civil-time and solar-time models should be trained and scored around clock changes. It calls itself a "non-empirical specification". Small journal, no citations listed in OpenAlex.
- *What ClockBreak does that it doesn't:* runs the experiment.

**Krstonijević, "Adaptive Load Forecasting Methodology Based on Generalized Additive Model with Automatic Variable Selection" (Sensors, 2022)** [full text]
https://doi.org/10.3390/s22197247

- Adds a daylight-saving indicator to yearly and weekly load profiles for New York zones. The effect shows up mostly around sunrise and sunset hours.
- *What ClockBreak does that it doesn't:* covers a law change, where that indicator loses its old meaning.

**"Solar-time reconstruction of electricity demand" (Energy Conversion and Management: X, 2026)** [unverified: publisher returned 403, repository timed out]
https://www.sciencedirect.com/science/article/pii/S2590174526002862

- Search results describe it as rebuilding Gran Canaria demand in real solar time.
- *Difference, from search results only:* a descriptive framework, not a test of forecast breakage.

### 3. Permanent clock changes and load shape (not forecasting)

**Bircan and Wirsching, "Daylight saving all year round? Evidence from a national experiment" (EBRD WP 251, 2020)** [full text]
https://www.ebrd.com/content/dam/ebrd_dxp/assets/pdfs/office-of-the-chief-economist/working-papers/working-papers-2020/WP-251.pdf

- Turkey stayed on summer time from 2016. Total use barely changed, but demand rose in the early morning and fell in the late afternoon.
- *What ClockBreak does that it doesn't:* measures forecast error, not policy effect.

**Küfeoğlu et al., "Daylight Saving Time policy and energy consumption" (Energy Reports, 2021)** [full text]
https://doi.org/10.1016/j.egyr.2021.08.025

- Same Turkish event, 2012 to 2020. Finds no measurable saving and no "noticeable continuous daily load shift". This conflicts with the paper above, so a small or null break is a realistic outcome here too.
- *What ClockBreak does that it doesn't:* measures forecast error, not policy effect.

**Shaffer, "Location matters: daylight saving time and electricity use" (2017)** [full text of the working paper]
https://mpra.ub.uni-muenchen.de/84053/

- Hourly data across Canadian provinces. The effect of daylight time differs by region, depending on sunrise and waking hours.
- *What ClockBreak does that it doesn't:* tests forecasting models, on the 2026 change.

### 4. Repairing load forecasts after a sudden change

**Obst, de Vilmarest and Goude, "Adaptive Methods for Short-Term Electricity Load Forecasting During COVID-19 Lockdown in France"** [abstract]
https://arxiv.org/abs/2009.06527

- Adapts additive models to lockdown demand with Kalman filters and fine-tuning, and borrows from Italy's earlier lockdown.
- This is the main overlap with Phase 4, and a method worth considering as a comparison.
- *What ClockBreak does that it doesn't:* the shock is a known one-hour shift on a known date, so a simple input fix can be compared with retraining.

**Other adaptation work.** None of these mention a clock change in what I read:

| Work | What it does | What ClockBreak adds |
|---|---|---|
| [Prabowo et al., COVID continual learning](https://arxiv.org/abs/2309.04296) [abstract] | Continual learning on 13 Melbourne building complexes | A clock-law shock and a control region |
| [DA-LSTM](https://arxiv.org/abs/2305.08767) [abstract] | LSTM that adapts to drift without a fixed threshold | Repair methods compared by days of data |
| [Heidrich et al., profiles](https://doi.org/10.1145/3538637.3539759) [full text] | Handles drift using load profiles, without costly retraining | A shift in timing, not mainly in level |
| [AdaCNP](https://arxiv.org/abs/2602.04609) [abstract] | Few-shot load forecasting for extreme weather | A lasting change, not a rare event |
| [Surgical Fine-Tuning](https://arxiv.org/abs/2210.11466) [abstract] | Shows the best layers to tune depend on the kind of shift | A test of that idea on load data |

**Design note from Surgical Fine-Tuning:** a clock change alters the meaning of an input, and that paper found early layers were best to tune for an input-level shift (image corruption). Consider adding "tune the first layer" beside "tune the last layer".

### 5. Pretrained time-series models on load

**"Time Series Foundation Models for Energy Load Forecasting on Consumer Hardware" (2026)** [page]
https://arxiv.org/html/2602.10848

- Runs Chronos-Bolt, Chronos-2, Moirai-2 and TinyTimeMixer on Texas load using a CPU, including COVID, winter storm and holiday periods. No mention of daylight saving.
- *What ClockBreak does that it doesn't:* tests a clock-law change, with a control region and repair.

**Kreusel et al., "On the Encoding of Calendar Features in Covariate-Informed Time Series Foundation Models" (2026)** [abstract]
https://arxiv.org/abs/2610.13676

- Shows that how calendar inputs are encoded changes accuracy a lot, mostly on holidays.
- *What ClockBreak does that it doesn't:* tests what happens when the calendar input itself changes meaning.

### 6. Code and products

| Project | What it does | What ClockBreak adds |
|---|---|---|
| [YoussefMoein/alberta-load-forecasting](https://github.com/YoussefMoein/alberta-load-forecasting) [page] | PyTorch day-ahead Alberta forecasts; README reports 1.30% MAPE. Tests end July 2025 | Everything from November 2026 on |
| [Sameed11/electricity-consumption-forecasting](https://github.com/Sameed11/electricity-consumption-forecasting) [page] | Turkish load with LightGBM, PyTorch LSTM, MLflow, FastAPI and drift-triggered retraining through the COVID shock. Data starts 2015-12-31, so it spans the 2016 change, but the README doesn't analyse it | The clock change as the subject |
| [AbdulAliMamnun/adaptive_load_forecast](https://github.com/AbdulAliMamnun/adaptive_load_forecast) [page] | Online learning and drift detection on California load | A known cause and a control region |
| [Bagherzadeh drift comparison](https://github.com/FariborzBagherzadeh/Comparative-Evaluation-of-Drift-Detection-Methods-for-Incremental-Fine-Tuning) [page] | Compares drift alarms that trigger LSTM fine-tuning on heat load, including false alarms and delay | A real law change on grid load |

- **Tooling overlap:** the Turkish project already has nearly the same stack. The stack is not what sets ClockBreak apart; the question is.
- **Amperon** [page] sells load forecasts and says its models retrain hourly and absorb seasonal and clock changes: https://www.amperon.co/blog/seasonal-change-forecasting-problems. *ClockBreak adds:* a public, reproducible test.
- **Itron** [page] discusses permanent daylight time for US load, expecting more morning and less evening lighting load: https://na.itron.com/w/permanent-daylight-saving-time. *ClockBreak adds:* measurements.
- **Hartigen** [page] warned Alberta market participants to review anything with clock assumptions, including load forecasting: http://www.hartigen.com/iso-market-edge/alberta-time-bill-31-aeso. *ClockBreak adds:* measurements.
- **A blog post on daylight saving and AI** [page] claims a 300% to 500% error spike with no source or experiment. Don't cite the number: https://ritwikjoshi.com/blog/daylight-saving-time-impact-on-ai. *ClockBreak adds:* an actual experiment.

## Pretrained model options

| Model | Licence | Size | CPU | Notes |
|---|---|---|---|---|
| [amazon/chronos-3-mini](https://huggingface.co/amazon/chronos-3-mini) (suggested) | Apache-2.0 | 46M | Card recommends it for "edge devices and CPUs with few cores" | Takes known future inputs. Training cutoff 2025-01-15, so it has not seen the test period. Card says fine-tuning is "coming soon" |
| [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) (backup) | Apache-2.0 | 120M | Card says CPU inference is supported | Takes known future inputs and supports fine-tuning, so use it if the pretrained model joins Phase 4 |

- **TimesFM licence trap:** [timesfm-2.5-200m-pytorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch) is Apache-2.0, but [timesfm-3.0-pytorch](https://huggingface.co/google/timesfm-3.0-pytorch) is under a non-commercial licence. The 2.5 card says nothing about CPU use.
- Licences were read from the model cards. No model was run.

## Facts checked

| Claim in the brief | Result |
|---|---|
| BC stopped changing clocks in November 2026 | **Mostly right.** The last change was 8 March 2026. 1 November was the skipped fall-back. BC is now UTC-7 all year ([BC government](https://www2.gov.bc.ca/gov/content/governments/celebrating-british-columbia/daylight-saving-time)) |
| Alberta stopped too | **Right.** UTC-6 all year from 1 November 2026 ([Alberta government](https://www.alberta.ca/albertas-new-time-system-abt)) |
| All of BC changed | **Not stated in the brief, but matters.** The Peace and northern Rockies region was already on UTC-7 all year, so its clocks didn't change. The southeast follows Alberta (same BC page) |
| Ontario changed its clocks, so it's the control | **Only partly right.** Ontario west of the 90th meridian stopped changing on 1 November 2026 ([CP24](https://www.cp24.com/news/canada/2026/10/13/ontario-to-move-northwest-regions-to-permanent-daylight-time/)) |
| "No model trained on past data has seen that" | **Too broad.** Turkey has been on permanent summer time since 2016. Say "no model trained only on BC or Alberta history" and treat even that as our reasoning, not a sourced fact |
| "One real event is thin evidence" | **There are more real events.** Turkey 2016, and the 2007 daylight-time extension, which Canada matched (Shaffer, above) |

**BC may reverse the change.** Its new government is reconsidering, with no decision or date as of 2 December 2026 ([CP24](https://www.cp24.com/news/canada/2026/12/02/bc-reconsiders-skipping-time-change-but-alberta-has-no-plans-to-follow-suit/)). A reversal would cut the BC test short, but would add another event to study.

### Data traps found on the way

- **Ontario control:** the operator's zonal file has a separate Northwest column (3.6% of Ontario demand in the last hour of 24 December). Subtract it for a cleaner control. The zone may not match the 90th meridian exactly. ([file](https://reports-public.ieso.ca/public/DemandZonal/PUB_DemandZonal_2026.csv))
- **Ontario timestamps:** that file has 24 rows on both 2026 clock-change days, which points to fixed standard time all year. Convert to local time before building clock inputs.
- **Alberta timestamps:** the operator's home page says all data after 1 November is in Alberta Time and that the correct label will appear in Q1 2027 ([AESO](https://www.aeso.ca/)). Another project reports the hour column was renamed from `Date (MST)` to `Date (MDT)` from the October 2026 file ([pull request](https://github.com/raahem-cad/aeso-supply-log/pull/1)). **A one-hour labelling mistake here would look exactly like the effect being studied, so test for it.**
- **BC data:** hourly load is published for January to November 2026, with yearly files back to 2001 and a current hourly file that lags by a day or more ([BC Hydro](https://www.bchydro.com/energy-in-bc/operations/transmission/transmission-system/balancing-authority-load-data/historical-transmission-data.html)). I did not manage to open the files, so their time labels are unverified.

## Suggested changes to the plan

1. Use Ontario minus its Northwest zone as the control.
2. Add Turkey 2016 as a second real event, if the hourly data can be obtained. Consider the 2007 extension for BC, Alberta and Ontario.
3. Say in advance what a null result looks like, since the two Turkish studies disagree on whether load shifted.
4. Add first-layer tuning to the repair methods.

## Search terms used

Web searches, about 40, grouped:

- **Law changes:** load forecasting after daylight saving was abolished in Turkey 2016, Russia 2011 and 2014 (English and Russian), Mexico 2022, Jordan, Syria and Morocco, the EU proposal; BC and Alberta permanent daylight time with BC Hydro, AESO, demand, forecast, morning peak
- **Methods:** daylight-saving handling in short-term load forecasting; solar elevation versus clock hour; simulated clock shift; time-zone change and dataset shift; drift adaptation and COVID; retrain versus last-layer tuning versus reweighting
- **Pretrained models:** foundation models on electricity load; robustness to calendar, phase and timestamp shift
- **Sites:** Kaggle notebooks, Hacker News, Itron, Hartigen, Amperon, Yes Energy

Direct queries:

- **GitHub** repository, code and issue search: daylight saving with load forecasting or electricity; Alberta, AESO, BC Hydro and Turkey load forecasting; DST abolition; permanent daylight time; clockbreak
- **arXiv** API: "daylight saving" with load forecasting, electricity demand, concept drift and distribution shift. No hits on any of the four
- **OpenAlex:** daylight saving, clock change, civil and solar time with load forecasting; Morocco, Jordan, Russian and Turkish terms
- **Hacker News** search: six queries. Threads on the BC change, none on forecasting

## Limits

- Google Scholar was not searched directly. OpenAlex and web search stood in for it.
- Kaggle was covered only through web search, not its own search.
- Nothing relevant turned up for Russia, Mexico, Morocco, Jordan or Syria. Local-language work may exist, especially in Turkish, Russian and Arabic.
- Utilities and forecasting vendors rarely publish internal tests, so private work on this is likely and can't be ruled out.
- The change is eight weeks old. Papers or projects on it could appear soon, so repeat this search before publishing.
- GitHub projects were judged from their READMEs, not their code.
- The name `clockbreak` is already used by at least three unrelated GitHub repositories.
