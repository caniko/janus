# Sealed v6 External Holdout — Author Provenance Verification Outreach Kit

**Status:** Drafts audited and ready for operator review and manual dispatch (no emails sent automatically).
**Related audit:** [`verification/unopened_pool_audit_v6.json`](../../verification/unopened_pool_audit_v6.json) (Sealed v6 remains **FROZEN**; `ship: false`).
**Blind guardrail:** Every request asks strictly for animal/preparation provenance and recording-format metadata (never ground-truth spike times, waveforms, SNRs, or sorting scores).

---

## Quick Dispatch Summary

| # | Dataset / Archive | Verified Recipients | Subject Line | Why It Unlocks / De-risks Sealed v6 |
|---|---|---|---|---|
| 1 | `CRCNS spe-1` / DANDI `000618` `paired_kampff` (32 ch, 30 kHz) | **To:** André Marques-Smith (`andrefmsmith@gmail.com`)<br>**Cc:** Gonçalo Lopes (`goncaloclopes@gmail.com`, fallback `contact@neurogears.org`), Joana P. Neto (`joanasneto@gmail.com`), Danbee Kim (`danbee.t.kim@gmail.com`, fallback `danbee@alum.mit.edu`) | `Quick provenance question (2 min): rat-to-session mapping for CRCNS spe-1 (Marques-Smith et al., 2018)` | Resolves whether 4+ of the 11 unopened 32-ch 30 kHz Neuropixels recordings (`c16–c46`, 6 sessions across 4 dates) come from distinct rats disjoint from excluded `c14`. |
| 2 | `PAIRED_MEA64C_YGER` / Zenodo `1205233` (64/252 ch, 20 kHz) | **To:** Pierre Yger (`pierre.yger@inserm.fr`), Olivier Marre (`olivier.marre@inserm.fr`, fallback `olivier.marre@gmail.com`) | `Quick provenance question (2 min): recording-to-retina/mouse mapping for Zenodo 1205233 (Yger et al., 2018)` | Resolves recording-to-retina and retina-to-mouse independence across the 19 Zenodo / 18 SpikeForest `YYYYMMDD_patchN` recordings (14 dates; two retinas can derive from one mouse). |
| 3 | `CRCNS hc-1` / `PAIRED_CRCNS_HC1` (12 ch & 6 ch, 20 kHz) | **To:** György Buzsáki (`Gyorgy.Buzsaki@nyulangone.org`, legacy fallback `Gyorgy.Buzsaki@nyumc.org`)<br>**Cc:** Anton Sirota (`sirota@bio.lmu.de` — **do NOT use stale `sirota@rutgers.edu`**) | `Quick confirmation (2 min): animal IDs and 12-ch XML metadata in CRCNS hc-1 (D157–D189)` | Confirms one-rat-per-ID uniqueness for the 5 12-ch (`D157, D163, D166, D170, D171`) and 5 6-ch (`D172, D180, D187, D188, D189`) 20 kHz rats in `IntraExtra.xls`, checks whether `d8131`, `d8211`, `d8321` have an animal mapping, and confirms `2x6` shank wiring (6 ungrouped XML segments), NeuroScope `int16` scaling, and frame-0 synchronization for the 12-ch `nChannels = 14` recordings. |

---

## 1. Marques-Smith et al. (2018) — `CRCNS spe-1` / DANDI `000618` `paired_kampff`

### Verified Recipient Metadata (Internal — Do Not Copy into Email)
- **Primary sources:** Marques-Smith et al. (2018 / v2 2020), *Recording from the same neuron with high-density CMOS probes and patch-clamp: a ground-truth dataset and an experiment in collaboration*, bioRxiv `10.1101/370080` (v1: 2018-07-23; v2: 2020-01-09); CRCNS `spe-1` (`dx.doi.org/10.6080/K0J67F4T`); `crcns_spe-1_data_description.pdf` (p. 4); `crcns_spe-2_data_description.pdf` (p. 5); `Data_Summary.xlsx` (SHA-256 `4460df57d0f335dd774ed4f4f45b0a5edbf42d2d76c466d2b4ce01de2fb69b5b`).
- **To:** André Marques-Smith — `andrefmsmith@gmail.com` (personal Gmail, durable; first author and listed dataset contact on bioRxiv `370080v2` and `crcns_spe-1_data_description.pdf` p. 4; ORCID `0000-0001-6879-2858`; currently Co-Founder & CTO, Atlas Mankind / Atlas; Sainsbury Wellcome Centre, UCL at time of study).
- **Cc:**
  - Gonçalo Lopes — `goncaloclopes@gmail.com` (personal Gmail, durable; listed `sc.io` corresponding author on bioRxiv `370080v2`; ORCID `0000-0003-0731-4945`; currently Director, NeuroGEARS Ltd; Sainsbury Wellcome Centre, UCL at time of study; verified public organization fallback `contact@neurogears.org` via `neurogears.org/about-us`).
  - Joana P. Neto — `joanasneto@gmail.com` (personal Gmail, durable; second author on `spe-1`, first author and listed data contact on `spe-2` in `crcns_spe-2_data_description.pdf` p. 5; ORCID `0000-0001-7237-8916`; currently Lead Sensors Engineer, Atlas; formerly CENIMAT/i3N FCT NOVA and Sainsbury Wellcome Centre, UCL / Champalimaud).
  - Danbee Kim — `danbee.t.kim@gmail.com` (personal Gmail, durable; listed `sc.io` corresponding author on bioRxiv `370080v2`; independent neuroscientist/educator at `danbeekim.org`, PhD Champalimaud Centre for the Unknown; **verified fallback:** `danbee@alum.mit.edu` via `danbeekim.org/assets/files/cv/DanbeeKim_CV_2026.pdf`).
- **INTERNAL OPERATOR NOTE (DO NOT email and DO NOT mention in the sendable email body):** Adam R. Kampff (`a.kampff@ucl.ac.uk`, also listed as `adam.kampff@gmail.com` in `spe-2` docs; ORCID `0000-0003-3079-019X`; senior author on `370080v2`) passed away in December 2025 (Champalimaud Foundation tribute, 9 December 2025, `fchampalimaud.org/news/farewell-tribute-adam-kampff`). Exclude both of his addresses from the recipient list.

### Ready-to-Send Email Draft (Copy-Pasteable Body Only)

**Subject:** `Quick provenance question (2 min): rat-to-session mapping for CRCNS spe-1 (Marques-Smith et al., 2018)`

Dear André (and copying Gonçalo, Joana, and Danbee),

We are running a blind, animal-disjoint holdout benchmark for extracellular spike sorting using the DANDI `000618` / CRCNS `spe-1` paired Neuropixels + patch-clamp dataset (Marques-Smith et al., 2018, bioRxiv 370080).

Because cell `c14` (Session 5, `2017-11-28`) is already in our development set, our evaluation protocol permanently excludes `c14`'s rat and requires verified distinct rats across any holdout panel. Neither `Data_Summary.xlsx`, the CRCNS `spe-1` documentation, nor the preprint methods list a rat ID or state whether urethane sessions across dates were strictly terminal. In addition, Fiáth et al. (2021, *Sci. Rep.* 11:2028, Table 1) report 6 rats across 7 penetrations (`c5, c8, c12, c24, c26, c32, c45`) without naming which pair shared a rat.

Could you help with **either (A) or (B)** below? Either takes about two minutes and lets us certify animal-disjoint splits without touching any ground-truth files:

**Option A — Session-to-rat ID table** (arbitrary labels such as Rat A, Rat B, … are completely fine):

| Session (`Data_Summary.xlsx` col D) | Date (col C) | Cells in DANDI `000618` | Same rat as `c14`? (Y/N) | Arbitrary Rat ID |
|---:|---|---|---:|---|
| 5 | `2017-11-28` | `c14` *(excluded)* | Yes | Rat A |
| 6 | `2017-12-05` | `c16` | | |
| 7 | `2017-12-05` | `c19` | | |
| 8 | `2017-12-07` | `c21`, `c24` | | |
| 9 | `2017-12-07` | `c26`, `c27`, `c28` | | |
| 14 | `2018-01-30` | `c42` | | |
| 15 | `2018-02-01` | `c44`, `c45`, `c46` | | |

**Option B — Two quick Yes/No questions** (if a per-session log is no longer handy):
1. Was every urethane recording date (`1.4–1.8 g/kg` i.p., UK Home Office licenses `I6A5C9913` / `70/8116`) an acute, terminal preparation with **no rat reused across dates**? (**Yes / No**)
2. On dates with two sessions (`6` & `7` on `2017-12-05`; `8` & `9` on `2017-12-07`), were both sessions recorded in the **same rat** (e.g., two probe insertions) or **two different rats**? (**Same rat / Different rats / Varies**)

*(Optional, only if readily available for Joana or Gonçalo: if a rat-to-date mapping also exists for the 11 rats across the 14 recording dates in CRCNS `spe-2` / Neto et al. 2016, we would appreciate it, though `spe-1` above is our main question.)*

Thank you for making these paired datasets open to the community and for any quick pointer you can share.

Best regards,
[Operator Name]
[Affiliation / Contact]

---

## 2. Yger & Marre (2018) — `PAIRED_MEA64C_YGER` / Zenodo `1205233`

### Verified Recipient Metadata (Internal — Do Not Copy into Email)
- **Primary sources:** Yger et al. (2018), *A spike sorting toolbox for up to thousands of electrodes validated with ground truth recordings in vitro and in vivo*, *eLife* 7:e34518 (`doi:10.7554/eLife.34518`, PMC5897014); Spampinato et al. (2018-03-22), *Ground truth recordings for validation of spike sorting algorithms*, Zenodo `1205233` (`doi:10.5281/zenodo.1205233`).
- **To:**
  - Pierre Yger — `pierre.yger@inserm.fr` (verified current on `pro.univ-lille.fr/pierre-yger`; Chargé de recherche INSERM, U1172 Lille Neuroscience & Cognition, Université de Lille, since Jan 2024; formerly Institut de la Vision, INSERM UMRS 968, Paris; ORCID `0000-0003-1376-5240`). **Address hygiene note:** `@inserm.fr` is portable across INSERM units and confirmed active at Lille; `yger.net/contact` still displays his former Paris affiliation while listing the same `@inserm.fr` address and a web contact form as secondary fallback.
  - Olivier Marre — `olivier.marre@inserm.fr` (verified current on `institut-vision.org/chercheurs/olivier-marre`; Research Director INSERM DR2 & Team Leader, Institut de la Vision, Paris; ORCID `0000-0002-0090-6190`). **Verified fallback:** `olivier.marre@gmail.com` (listed correspondence email in *eLife* `34518` / PMC5897014).

### Ready-to-Send Email Draft (Copy-Pasteable Body Only)

**Subject:** `Quick provenance question (2 min): recording-to-retina/mouse mapping for Zenodo 1205233 (Yger et al., 2018)`

Dear Pierre and Olivier,

We are assembling a blind, animal-disjoint holdout benchmark for extracellular spike sorting and would like to confirm preparation provenance for your paired rd1 mouse retina loose-patch + 252-channel MEA dataset on Zenodo (`10.5281/zenodo.1205233`, also indexed in SpikeForest as `PAIRED_MEA64C_YGER`; Yger et al., 2018, *eLife* 7:e34518).

In *eLife* `34518`, the Results report 18 neurons across 14 intact retinas (16 shown in Fig. 2A), while Zenodo `1205233` hosts 19 `.tar.gz` recordings spanning 14 dates (18 of which appear in SpikeForest; `20160426_patch2` is only on Zenodo). Multiple `patchN` recordings on a given date may share a retina, and two intact retinas can come from the same mouse. To preserve strict blindness, we have not opened any archive bodies or `.triggers.npy` files.

Could you reply with **either (A) or (B)** below? Either takes about two minutes:

**Option A — Recording-to-retina and retina-to-mouse table** (arbitrary labels such as `Retina 1 / Mouse A` are completely fine):

| Recording (`Zenodo 1205233`) | In SpikeForest | Arbitrary Retina ID | Arbitrary Mouse ID |
|---|---:|---|---|
| `20160415_patch2` | Yes | | |
| `20160426_patch2` | No | | |
| `20160426_patch3` | Yes | | |
| `20170621_patch1` | Yes | | |
| `20170622_patch1` | Yes | | |
| `20170622_patch2` | Yes | | |
| `20170623_patch1` | Yes | | |
| `20170627_patch1` | Yes | | |
| `20170629_patch2` | Yes | | |
| `20170629_patch3` | Yes | | |
| `20170630_patch1` | Yes | | |
| `20170706_patch1` | Yes | | |
| `20170706_patch2` | Yes | | |
| `20170706_patch3` | Yes | | |
| `20170713_patch1` | Yes | | |
| `20170725_patch1` | Yes | | |
| `20170726_patch1` | Yes | | |
| `20170728_patch2` | Yes | | |
| `20170803_patch1` | Yes | | |

**Option B — Two quick Yes/No questions** (if a per-recording log is no longer handy):
1. Were recordings on **different dates** above always from **different mice**? (**Yes / No / Some dates shared a mouse**)
2. On the four multi-patch dates (`20160426`, `20170622`, `20170629`, `20170706`), did patches recorded on the same date come from the **same retina**, **two retinas of the same mouse**, or **different mice**? (**Same retina / Two retinas, same mouse / Different mice / Varies**)

Thank you for sharing this benchmark dataset and for any quick clarification you can provide.

Best regards,
[Operator Name]
[Affiliation / Contact]

---

## 3. Buzsáki Lab — CRCNS `hc-1` (`PAIRED_CRCNS_HC1`)

### Verified Recipient Metadata (Internal — Do Not Copy into Email)
- **Primary sources:** Henze et al. (2000), *J. Neurophysiol.* 84(1):390–400 (PMID `10899213`); Harris et al. (2000), *J. Neurophysiol.* 84(1):401–414 (PMID `10899214`); CRCNS `hc-1` (`crcns.org/data-sets/hc/hc-1/about`; public AWS Open Data mirror `s3://crcnsarchive/hc-1/live/IntraExtra.xls`, SHA-256 `e97f3ed792fd33a1fdfbd1ff89a58e73c57107c8f3a0dd17f2725aa66d3e285b`; `crcns-hc1-data-description.txt` v1.1, April 21, 2021); metadata-only XML mirror `jeffteeters/crcns_hc1` (commit `ec91db5fe5a32a07115df3ce0f4fc2afe29db34b`, `data_size_info.zip`, SHA-256 `7980bc0ea77850e2846c23d7ea233a8ee77b4825178d5b8b29c1d06c9754d4e6`).
- **To:** György Buzsáki — `Gyorgy.Buzsaki@nyulangone.org` (verified current on `med.nyu.edu/faculty/gyorgy-buzsaki`; Biggs Professor of Neuroscience, Dept. of Neuroscience & Professor, Dept. of Neurology, NYU Grossman School of Medicine; ORCID `0000-0002-3100-4800`). **Legacy/potentially stale alias flagged:** `Gyorgy.Buzsaki@nyumc.org` (still shown on `buzsakilab.com/wp/contact`, older NYU Medical Center domain — use as fallback only if `nyulangone.org` bounces).
- **Cc:** Anton Sirota — `sirota@bio.lmu.de` (verified current on `bio.lmu.de/en/research/research-fields/neurobiology/sirota-lab` and `bio.lmu.de/en/people/contact-page/anton-sirota-0e9e6b95.html`; Professor & Chair, Systems Neuroscience of Learning and Memory, Faculty of Biology, LMU Munich; listed `hc-1` data contact in `crcns-hc1-data-description.txt`). **STALE ADDRESS FLAGGED (DO NOT USE):** `sirota@rutgers.edu` (printed in `crcns-hc1-data-description.txt` from his former Rutgers affiliation; replaced by verified current `sirota@bio.lmu.de`).

### Ready-to-Send Email Draft (Copy-Pasteable Body Only)

**Subject:** `Quick confirmation (2 min): animal IDs and 12-ch XML metadata in CRCNS hc-1 (D157–D189)`

Dear Dr. Buzsáki and Dr. Sirota,

We are assembling an animal-disjoint blind holdout benchmark for extracellular spike sorting using the paired CA1 silicon-probe recordings in CRCNS `hc-1` (Henze et al., 2000; Harris et al., 2000; SpikeForest `PAIRED_CRCNS_HC1`).

In the CRCNS `hc-1` metadata sheet (`IntraExtra.xls`), the `animal` column maps the 12-extracellular-channel (`nChannels = 14`, `2x6 s.p.`, 20 kHz) folders to five IDs (`D157`: `d15711`, `d15712`; `D163`: `d16311`; `D166`: `d16613`; `D170`: `d17012`, `d17013`, `d17014`; `D171`: `d17111`) and the 6-extracellular-channel (`nChannels = 8`, `2x6 s.p.`, 20 kHz) folders to five additional IDs (`D172`, `D180`, `D187`, `D188`, `D189`).

Because `crcns-hc1-data-description.txt` notes discrepancies in other columns of `IntraExtra.xls` (recording time and file count) and caveats on channel roles and voltage-range metadata, could you confirm three quick points (takes ~2 minutes)?

1. **Animal IDs:** Does each distinct `animal` code in `IntraExtra.xls` (`D157`, `D163`, `D166`, `D170`, `D171`, `D172`, `D180`, `D187`, `D188`, `D189`) correspond strictly to a **separate acute rat** (one code = one unique animal, with no animal reused across codes)? (**Yes / No**)
2. **Unlisted 8-ch folders:** Is there an available animal-ID mapping for the three 20 kHz folders with 8-channel extracellular recordings (`d8131`, `d8211`, `d8321`) that are absent from `IntraExtra.xls`? (**Yes — can share / No — unavailable**)
3. **12-ch (`nChannels = 14`, 20 kHz) XML layout & scaling** across `D157`, `D163`, `D166`, `D170`, and `D171` (12 segments in SpikeForest; 11 excluding `D166`'s antidromic-drive segment `d16613.001`), where every NeuroScope `.xml` places channels `0..11` separate from intracellular/current channels `12..13`:
   a. **Shank wiring:** Six of those segments (`d15711.001`, `d15712.001–.003`, `d16311.001`, `d17012.001`) list all 12 extracellular sites (`0..11`) as a single XML group rather than two 6-site even/odd groups (as in `d16311.002`, `d16613.001`, `d17013.002–.003`, `d17111.001`, `d17111.003`). For those 6 ungrouped segments, what is the `2x6` shank assignment (e.g., `0..5` vs. `6..11`, or even/odd contacts), and is site pitch / inter-shank spacing standard across segments (or documented by `hextrode chans` in `IntraExtra.xls`)?
   b. **Calibration & clock:** Are extracellular channels `0..11` strictly wideband probe sites (no filtered intracellular copies) in signed little-endian `int16`, scaled via standard NeuroScope voltage scaling (`voltageRange / (2^nBits * amplification)` — `~0.305 µV/count` for `voltageRange = 20 V`, `nBits = 16`, `amplification = 1000`, `offset = 0`) and synchronously clocked from frame 0 with channels `12..13`? (**Yes / Exceptions**)

Thank you for preserving and sharing `hc-1` with the community.

Best regards,
[Operator Name]
[Affiliation / Contact]
