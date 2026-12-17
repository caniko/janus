# Sealed v6 External Holdout — Author Provenance Verification Outreach Kit

**Status:** Drafts ready for operator review and manual dispatch (no emails sent automatically).  
**Related audit:** [`verification/unopened_pool_audit_v6.json`](../../verification/unopened_pool_audit_v6.json) (Sealed v6 remains **FROZEN**; `ship: false`).  
**Blind guardrail:** Every request asks strictly for animal/preparation provenance metadata (never ground-truth spike times, waveforms, SNRs, or sorting scores).

---

## Quick Dispatch Summary

| # | Dataset / Archive | Verified Recipients | Subject Line | Why It Unlocks / De-risks Sealed v6 |
|---|---|---|---|---|
| 1 | `CRCNS spe-1` / DANDI `000618` `paired_kampff` (32 ch, 30 kHz) | **To:** André Marques-Smith (`andrefmsmith@gmail.com`)<br>**Cc:** Gonçalo Lopes (`goncaloclopes@gmail.com`), Joana P. Neto (`joanasneto@gmail.com`), Danbee Kim (`danbee.t.kim@gmail.com`) | `Quick provenance question (2 min): rat-to-session mapping for CRCNS spe-1 (Marques-Smith et al., 2018)` | Resolves whether 4+ of the 11 unopened 32-ch 30 kHz Neuropixels recordings (`c16–c46`, 4 dates) come from distinct rats disjoint from excluded `c14`. |
| 2 | `PAIRED_MEA64C_YGER` / Zenodo `1205233` (64/252 ch, 20 kHz) | **To:** Pierre Yger (`pierre.yger@inserm.fr`), Olivier Marre (`olivier.marre@inserm.fr`, alt `olivier.marre@gmail.com`) | `Quick provenance question (2 min): recording-to-retina/mouse mapping for Zenodo 1205233 (Yger et al., 2018)` | Resolves retina-to-mouse independence across the 18–19 archived `YYYYMMDD_patchN` recordings (14 dates; two retinas can derive from one mouse). |
| 3 | `CRCNS hc-1` / `PAIRED_CRCNS_HC1` (12 ch & 6 ch, 20 kHz) | **To:** György Buzsáki (`Gyorgy.Buzsaki@nyulangone.org`, alt `Gyorgy.Buzsaki@nyumc.org`)<br>**Cc:** Anton Sirota (`sirota@bio.lmu.de`) | `Quick confirmation (1 min): animal IDs in CRCNS hc-1 IntraExtra.xls (D157–D189, d8131–d8321)` | Confirms one-rat-per-ID uniqueness for the 5 newly verified 12-ch 20 kHz rats (`D157, D163, D166, D170, D171`) in `IntraExtra.xls` and checks whether `d8131/d8211/d8321` have a rat mapping. |

---

## 1. Marques-Smith et al. (2018) — `CRCNS spe-1` / DANDI `000618` `paired_kampff`

### Verified Recipient Metadata
- **Primary source:** Marques-Smith et al. (2018), *Recording from the same neuron with high-density CMOS probes and patch-clamp: a ground-truth dataset and an experiment in collaboration*, bioRxiv `10.1101/370080v2`; CRCNS `spe-1` (`dx.doi.org/10.6080/K0J67F4T`); `crcns_spe-2_data_description.pdf` (p. 5).
- **To:** André Marques-Smith — `andrefmsmith@gmail.com` (first author; Sainsbury Wellcome Centre, UCL at time of study; ORCID `0000-0001-6879-2858`).
- **Cc:**
  - Gonçalo Lopes — `goncaloclopes@gmail.com` (listed corresponding author on bioRxiv `370080v2`; Sainsbury Wellcome Centre, UCL at time of study).
  - Joana P. Neto — `joanasneto@gmail.com` (second author on `spe-1`, first author and data contact on `spe-2`; Sainsbury Wellcome Centre, UCL / Champalimaud / CENIMAT).
  - Danbee Kim — `danbee.t.kim@gmail.com` (listed corresponding author on bioRxiv `370080v2`).
- **Recipient hygiene note (do NOT email):** Adam R. Kampff (`a.kampff@ucl.ac.uk`, senior author on `370080v2`) passed away in December 2025 (Champalimaud Foundation tribute, 9 December 2025). Do not include his address in the recipient line.

### Ready-to-Send Email Draft

**Subject:** `Quick provenance question (2 min): rat-to-session mapping for CRCNS spe-1 (Marques-Smith et al., 2018)`

Dear André (and copying Gonçalo, Joana, and Danbee),

We are running a strictly blind, animal-disjoint holdout benchmark for extracellular spike sorting using the DANDI `000618` / CRCNS `spe-1` paired Neuropixels + patch-clamp dataset (Marques-Smith et al., 2018, bioRxiv 370080).

Because cell `c14` (Session 5, `2017-11-28`) has already been opened in our development set, our blind protocol permanently excludes `c14`'s rat and requires verified distinct rats across any holdout panel. We have checked `Data Summary.xlsx`, the CRCNS `spe-1` documentation, and the preprint methods—none of which list an explicit rat ID or explicitly state whether urethane sessions across dates were strictly terminal—and Fiáth et al. (2021, *Sci. Rep.*, Table 1) note 6 rats for 7 penetrations (`c5, c8, c12, c24, c26, c32, c45`) without naming which pair shared a rat.

Could you help us with **either (A) or (B)** below? Either takes about two minutes and would let us certify animal-disjoint holdouts without touching any ground-truth files:

**Option A — Session-to-rat ID table** (even arbitrary labels like Rat A, Rat B, … are completely sufficient):

| Session (`Data Summary.xlsx` col D) | Date (col C) | Cells in DANDI `000618` | Same rat as `c14`? (Y/N) | Arbitrary Rat ID |
|---:|---|---|---:|---|
| 5 | `2017-11-28` | `c14` *(excluded)* | Yes | Rat A |
| 6 | `2017-12-05` | `c16` | | |
| 7 | `2017-12-05` | `c19` | | |
| 8 | `2017-12-07` | `c21`, `c24` | | |
| 9 | `2017-12-07` | `c26`, `c27`, `c28` | | |
| 14 | `2018-01-30` | `c42` | | |
| 15 | `2018-02-01` | `c44`, `c45`, `c46` | | |

**Option B — Two quick Yes/No confirmations** (if a per-session log is no longer handy):
1. Was every urethane recording date (`1.4–1.8 g/kg` i.p., UK Home Office license `70/8116`) strictly an acute, terminal (non-recovery) preparation with **zero rat reuse across dates**? (**Yes / No**)
2. On dates with two sessions (`6` & `7` on `2017-12-05`; `8` & `9` on `2017-12-07`), were both sessions recorded in the **same rat** (e.g., two probe insertions) or **two different rats**? (**Same rat / Different rats / Varies**)

*(Optional, only if readily available for Joana/Gonçalo: if a rat-to-date mapping also exists for the 11 rats across the 14 recording dates in CRCNS `spe-2` / Neto et al. 2016, we would be grateful, though `spe-1` above is our primary question.)*

Thank you very much for making these paired datasets open to the community and for any quick pointer you can share.

Best regards,  
[Operator Name]  
[Affiliation / Contact]

---

## 2. Yger & Marre (2018) — `PAIRED_MEA64C_YGER` / Zenodo `1205233`

### Verified Recipient Metadata
- **Primary source:** Yger et al. (2018), *A spike sorting toolbox for up to thousands of electrodes validated with ground truth recordings in vitro and in vivo*, eLife 7:e34518 (`doi:10.7554/eLife.34518`); Spampinato et al. (2018), Zenodo `1205233` (`doi:10.5281/zenodo.1205233`).
- **To:**
  - Pierre Yger — `pierre.yger@inserm.fr` (first author; Chargé de recherche INSERM, U1172 Lille Neuroscience & Cognition, Université de Lille; formerly Institut de la Vision, INSERM UMRS 968, Paris; ORCID `0000-0003-1376-5240`; verified via `pro.univ-lille.fr/pierre-yger` and `yger.net/contact`).
  - Olivier Marre — `olivier.marre@inserm.fr` (alternate paper correspondence email `olivier.marre@gmail.com`; senior/corresponding author; Research Director INSERM, Institut de la Vision, Paris; ORCID `0000-0002-0090-6190`; verified via `institut-vision.org/chercheurs/olivier-marre` and eLife `34518`).

### Ready-to-Send Email Draft

**Subject:** `Quick provenance question (2 min): recording-to-retina/mouse mapping for Zenodo 1205233 (Yger et al., 2018)`

Dear Pierre and Olivier,

We are assembling a strictly blind, animal-disjoint holdout panel for extracellular spike sorting evaluation and would like to verify preparation provenance for your paired mouse rd1 retina loose-patch + 252-channel MEA dataset on Zenodo (`10.5281/zenodo.1205233`, also indexed in SpikeForest as `PAIRED_MEA64C_YGER`, Yger et al., 2018, *eLife* 7:e34518).

In eLife `34518` (Fig. 2A), 16 neurons are reported across 14 intact retinas, while Zenodo `1205233` hosts 19 `.tar.gz` recordings spanning 14 dates (18 of which appear in SpikeForest). Because multiple `patchN` recordings on a given date may come from the same retina—and two intact retinas can come from a single mouse—we cannot certify animal-disjoint splits from filenames alone, and we have intentionally not opened any archive bodies or `.triggers.npy` files to preserve strict blindness.

Could you reply with a brief **recording-to-retina and retina-to-mouse grouping** (arbitrary labels such as `Retina 1 / Mouse A` are completely fine) for the archived files below, or confirm whether a mapping rule holds (e.g., whether each recording date used a distinct mouse)?

| Recording (`Zenodo 1205233`) | SpikeForest `PAIRED_MEA64C_YGER` | Arbitrary Retina ID | Arbitrary Mouse ID |
|---|---:|---|---|
| `20160415_patch2` | Yes | | |
| `20160426_patch2` | No | | |
| `20160426_patch3` | Yes | | |
| `20170621_patch1` | Yes | | |
| `20170622_patch1`, `patch2` | Yes (both) | | |
| `20170623_patch1` | Yes | | |
| `20170627_patch1` | Yes | | |
| `20170629_patch2`, `patch3` | Yes (both) | | |
| `20170630_patch1` | Yes | | |
| `20170706_patch1`, `patch2`, `patch3` | Yes (all 3) | | |
| `20170713_patch1` | Yes | | |
| `20170725_patch1` | Yes | | |
| `20170726_patch1` | Yes | | |
| `20170728_patch2` | Yes | | |
| `20170803_patch1` | Yes | | |

One quick Yes/No question as well:
- For recordings on **different dates** above, were they always from **different mice**? (**Yes / No / Some dates shared a mouse**)

Thank you very much for sharing this benchmark dataset and for any quick clarification you can provide.

Best regards,  
[Operator Name]  
[Affiliation / Contact]

---

## 3. Buzsáki Lab — CRCNS `hc-1` (`PAIRED_CRCNS_HC1`)

### Verified Recipient Metadata
- **Primary source:** Henze et al. (2000), *J. Neurophysiol.* 84(1):390–400; Harris et al. (2000), *J. Neurophysiol.* 84(1):401–414; CRCNS `hc-1` (`crcns.org/data-sets/hc/hc-1/about`; public AWS Open Data mirror `s3://crcnsarchive/hc-1/live/IntraExtra.xls`, SHA-256 `e97f3ed792fd33a1fdfbd1ff89a58e73c57107c8f3a0dd17f2725aa66d3e285b`).
- **To:** György Buzsáki — `Gyorgy.Buzsaki@nyulangone.org` (alternate lab website address `Gyorgy.Buzsaki@nyumc.org`; Biggs Professor of Neuroscience, NYU Neuroscience Institute, NYU Grossman School of Medicine; verified via `med.nyu.edu/faculty/gyorgy-buzsaki` and `buzsakilab.com/wp/contact`).
- **Cc:** Anton Sirota — `sirota@bio.lmu.de` (Professor, Faculty of Biology, LMU Munich; listed `hc-1` data contact in `crcns-hc1-data-description.txt`; verified via `bio.lmu.de/en/research/research-fields/neurobiology/sirota-lab`).

### Ready-to-Send Email Draft

**Subject:** `Quick confirmation (1 min): animal IDs in CRCNS hc-1 IntraExtra.xls (D157–D189, d8131–d8321)`

Dear Dr. Buzsáki and Dr. Sirota,

We are assembling an animal-disjoint blind holdout benchmark for extracellular spike sorting using the paired CA1 silicon-probe recordings in CRCNS `hc-1` (Henze et al., 2000; Harris et al., 2000; SpikeForest `PAIRED_CRCNS_HC1`).

From the public CRCNS `hc-1` metadata sheet (`IntraExtra.xls` on the AWS Open Data mirror `s3://crcnsarchive/hc-1/live/IntraExtra.xls`), we see an explicit `animal` column mapping the 12-channel (`2x6 s.p.`, 20 kHz) folders to five distinct IDs (`D157`: `d15711`, `d15712`; `D163`: `d16311`; `D166`: `d16613`; `D170`: `d17012`, `d17013`, `d17014`; `D171`: `d17111`) and the 6-channel (`2x6 s.p.`, 20 kHz) folders to five additional IDs (`D172`, `D180`, `D187`, `D188`, `D189`).

Because `crcns-hc1-data-description.txt` notes minor metadata discrepancies in other columns of `IntraExtra.xls`, could you confirm two quick points (takes ~1 minute)?

1. Does each distinct `animal` code in `IntraExtra.xls` (`D157`, `D163`, `D166`, `D170`, `D171`, `D172`, `D180`, `D187`, `D188`, `D189`) correspond strictly to a **separate acute rat** (one code = one unique animal, zero reuse across codes)? (**Yes / No**)
2. Is there a public animal-ID mapping for the three 8-channel 20 kHz folders (`d8131`, `d8211`, `d8321`) that are not listed in `IntraExtra.xls`? (**Yes — can share / No — unavailable**)

Thank you very much for preserving and sharing `hc-1` for the community.

Best regards,  
[Operator Name]  
[Affiliation / Contact]
