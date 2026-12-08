# `qristal` Benchmark Methodology & Full Results (`1,374` Images)

This document records the evaluation methodology and verified results of **`qristal v0.2.0`** against 9 widely deployed classical and machine-learning QR engines across **1,374 images** (`860` independent third-party real-camera images + `514` optical-physics & adversarial negative images).

---

## 1. Corpus Composition (`1,374` Total Images)

| Suite | Source Corpus | Images | Positives / Negatives & Validation Rule |
| :--- | :--- | :---: | :--- |
| **Suite A: Labeled Public Camera & Cross-Symbology** | `ZXing-C++` (`291`) + `OpenCV` (`70`) + `BoofCV decoding` (`26`) + `rqrr` (`12`) | **`399`** | • **`242` ground-truth positives** (`229` single-QR incl. `12` upstream ZXing `!` hard cases + `13` multi-QR), scored by **exact payload string match**<br>• **`157` real-world negatives** (`46` natural scenes + `90` Aztec / DataMatrix / MaxiCode / PDF417 / corrupted-ECC + `21` MicroQR / rMQR / Model 1 near-variants) |
| **Suite B: BoofCV Real-World QR Benchmark V2** | Peter Abeles `qr-benchmark` (`detection` subset, unresized smartphone/DSLR photos up to `4032x3024` `12.2 MP`) | **`461`** | • **`295` single-QR photos + `166` multi-QR photos** (**`1,153` labeled QR symbol instances**)<br>• 14 physical categories (`nominal`, `glare`, `curved`, `rotations`, `blurred`, `close`, `damaged`, `bright_spots`, `brightness`, `pathological`, `monitor`, `noncompliant`, `shadows`, `lots`)<br>• Cross-checked via 9-family consensus audit (`0` consensus misdecodes) |
| **Suite C: 21-Axis Optical-Physics & Adversarial Negatives** | Deterministic ray-traced optical camera simulator (`seed=20261206`) | **`514`** | • **`297` physical-cliff positives** (`283` within information-theoretic capacity + `14` beyond hard capacity)<br>• **`217` adversarial near-QR negatives** (`80` corrupted QRs beyond RS correction radius + `137` 3D-warped non-QR grids & finder decoys) |
| **Total** | **5 Independent Sources** | **`1,374`** | **`1,000` positive images (`1,916` QR instances) + `374` negative images (`353` strict non-QR family negatives)** |

### Measurement Protocol
- **Hardware & Input Parity**: All engines were measured sequentially on the same Apple Silicon macOS host. Both `qristal Native` and `@qristal/web` received **unresized native sensor pixels** (up to `4032x3024` `12.2 MP`, `48.8 MB` RGBA per frame)—zero pre-downscaling or per-suite tuning.
- **Timing Scope**: Pure in-memory decode execution time (excluding disk I/O and PNG/JPEG container decompression).
- **Zero-False-Positive Audit**: Every negative image (`353` strict non-QR + `21` MicroQR/rMQR/Model 1 variants = `374` total) is tested with full search enabled; any emitted ISO Model 2 payload counts as a false positive.

---

## 2. Master Competitor Comparison (`1,374` Images)

| Engine (Paradigm & Runtime) | External Weights | All Real-World Photos (`N=703`) | Suite A Single Exact (`N=229`) | ZXing `!` Hard (`N=12`) | BoofCV Single (`N=295`) | BoofCV All Photos (`N=461`) | BoofCV Multi Instances (`1,153`) | Suite C Physics (`297` / `283`) | Non-QR FPR (`N=353`) | Overall `P50` / `P95` (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qristal v0.2 Web`** *(`@qristal/web` Wasm SIMD128, Offline)* | **`0 B`** | **`649/703 (92.3%)`** | **`223/229 (97.4%)`** | **`12/12 (100%)`** | **`259/295 (87.8%)`** | **`413/461 (89.6%)`** | **`900/1153 (78.1%)`** | **`244/297 (82.2%)` / `85.2%`** | **`0/353 (0.0%)`** | `40.0` / `854.8` |
| **`qristal v0.2 Native`** *(ARM64 NEON, Offline)* | **`0 B`** | **`642/703 (91.3%)`** | **`223/229 (97.4%)`** | `11/12 (91.7%)` | **`254/295 (86.1%)`** | **`406/461 (88.1%)`** | **`882/1153 (76.5%)`** | **`241/297 (81.1%)` / `84.1%`** | **`0/353 (0.0%)`** | `46.4` / `878.9` |
| **`qristal v0.2 Native`** *(`42ms` Realtime on `12.2MP`)* | **`0 B`** | `525/703 (74.7%)` | `199/229 (86.9%)` | `4/12 (33.3%)` | `209/295 (70.8%)` | `313/461 (67.9%)` | `456/1153 (39.5%)` | `174/297 (58.6%)` / `60.8%` | **`0/353 (0.0%)`** | **`36.5` / `65.2`** |
| **`qristal v0.2 Web`** *(`42ms` Realtime on `12.2MP`)* | **`0 B`** | `513/703 (73.0%)` | `197/229 (86.0%)` | `4/12 (33.3%)` | `208/295 (70.5%)` | `303/461 (65.7%)` | `438/1153 (38.0%)` | `178/297 (59.9%)` / `62.2%` | **`0/353 (0.0%)`** | **`37.3` / `62.2`** |
| **Apple Vision** *(macOS CoreML / ANE ML)* | OS Proprietary | `635/703 (90.3%)` | `218/229 (95.2%)` | `9/12 (75.0%)` | `252/295 (85.4%)` | `403/461 (87.4%)` | `642/1153 (55.7%)` | `180/297 (60.6%)` / `62.9%` | `0/353 (0.0%)` | `18.5` / `53.1` |
| **YOLOv8s-seg + ZXing** *(PyTorch MPS + C++)* | `24.0 MB` | `575/703 (81.8%)` | `204/229 (89.1%)` | `3/12 (25.0%)` | `221/295 (74.9%)` | `358/461 (77.7%)` | `770/1153 (66.8%)` | `208/297 (70.0%)` / `73.1%` | `0/353 (0.0%)`* | `87.9` / `130.2` |
| **ZXing-C++ v3.2.1 (`Full`)** *(Native C++20 SIMD)* | `0 B` | `574/703 (81.7%)` | `211/229 (92.1%)` | `2/12 (16.7%)` | `213/295 (72.2%)` | `350/461 (75.9%)` | `942/1153 (81.7%)` | `200/297 (67.3%)` / `70.3%` | `0/353 (0.0%)` | `1.1` / `35.0` |
| **ZXing-C++ v3.2.1 (`Fast`)** *(Single-Scale C++20)* | `0 B` | `453/703 (64.4%)` | `205/229 (89.5%)` | `0/12 (0.0%)` | `112/295 (38.0%)` | `235/461 (51.0%)` | `781/1153 (67.7%)` | `188/297 (63.3%)` / `66.1%` | `0/353 (0.0%)` | `0.4` / `14.2` |
| **Tencent WeChat QRCode** *(SSD-CNN + SR-CNN)* | `1.04 MB` | `532/703 (75.7%)` | `184/229 (80.3%)` | `4/12 (33.3%)` | `216/295 (73.2%)` | `337/461 (73.1%)` | `482/1153 (41.8%)` | `141/297 (47.5%)` / `49.5%` | `0/353 (0.0%)` | `17.1` / `173.2` |
| **rqrr v0.9.3** *(Native Rust `quirc`-family)* | `0 B` | `367/703 (52.2%)` | `123/229 (53.7%)` | `2/12 (16.7%)` | `139/295 (47.1%)` | `234/461 (50.8%)` | `350/1153 (30.4%)` | `158/297 (53.2%)` / `55.5%` | `0/353 (0.0%)` | `3.5` / `110.1` |
| **OpenCV v4.14 (`ArUco-QR`)** *(Native C++)* | `0 B` | `365/703 (51.9%)` | `115/229 (50.2%)` | `0/12 (0.0%)` | `144/295 (48.8%)` | `235/461 (51.0%)` | `692/1153 (60.0%)` | `121/297 (40.7%)` / `42.4%` | `0/353 (0.0%)` | `8.3` / `386.5` |
| **OpenCV v4.14 (`Multi+Curved`)** *(Native C++)* | `0 B` | `356/703 (50.6%)` | `125/229 (54.6%)` | `2/12 (16.7%)` | `126/295 (42.7%)` | `215/461 (46.6%)` | `261/1153 (22.6%)` | `103/297 (34.7%)` / `36.0%` | `0/353 (0.0%)` | `41.5` / `710.0` |
| **jsQR v1.4.0** *(Pure JavaScript)* | `0 B` | `262/703 (37.3%)` | `167/229 (72.9%)` | `1/12 (8.3%)` | `86/295 (29.2%)` | `92/461 (20.0%)` | `92/1153 (8.0%)` | `118/297 (39.7%)` / `41.3%` | `0/353 (0.0%)` | `33.1` / `1158.4` |

*\*All 4 `qristal v0.2` profiles achieved **`0 / 374 (0.0%)`** false positives across the combined negative set (`353` non-QR + `21` QR-family near-variants).*

---

## 3. Suite B: BoofCV V2 14 Physical Categories (`461` Real-Camera Photos)

Photo-level decode rate (`>= 1` Reed-Solomon verified QR symbol per photo):

| Category (Photos) | **`qristal v0.2 Web`** | **`qristal v0.2 Native`** | **Apple Vision** *(ANE)* | **YOLOv8s-seg** *(24MB)* | **WeChat** *(CNN+SR)* | **ZXing-C++** *(Full)* | **`rqrr`** *(Rust)* | **jsQR** *(JS)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`close`** *(Macro distortion, `40`)* | **`100.0%` (40/40)** | **`100.0%` (40/40)** | **`100.0%`** | **`100.0%`** | `65.0%` | `97.5%` | `82.5%` | `7.5%` |
| **`lots`** *(12MP 60-QR walls, `7`)* | **`100.0%` (7/7)** | **`100.0%` (7/7)** | `57.1%` | `57.1%` | `0.0%` | **`100.0%`** | `85.7%` | `0.0%` |
| **`monitor`** *(Screen Moiré, `17`)* | **`100.0%` (17/17)** | **`100.0%` (17/17)** | **`100.0%`** | `82.4%` | `82.4%` | **`100.0%`** | `17.6%` | `0.0%` |
| **`pathological`** *(Artistic / decoys, `23`)* | **`100.0%` (23/23)** | **`100.0%` (23/23)** | `78.3%` | `60.9%` | `91.3%` | `43.5%` | `43.5%` | `47.8%` |
| **`rotations`** *(3D rotations, `44`)* | **`100.0%` (44/44)** | **`100.0%` (44/44)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | `2.3%` |
| **`shadows`** *(Hard cast shadows, `14`)* | **`100.0%` (14/14)** | **`100.0%` (14/14)** | `92.9%` | `92.9%` | **`100.0%`** | `92.9%` | `71.4%` | `42.9%` |
| **`brightness`** *(Extreme exposure, `28`)* | **`96.4%` (27/28)** | `92.9%` (26/28) | `92.9%` | `85.7%` | `78.6%` | **`96.4%`** | `57.1%` | `0.0%` |
| **`nominal`** *(Standard handheld, `65`)* | `95.4%` (62/65) | **`96.9%` (63/65)** | **`96.9%`** | **`96.9%`** | `90.8%` | **`96.9%`** | `67.7%` | `52.3%` |
| **`noncompliant`** *(Off-spec quiet/ratio, `16`)* | `93.8%` (15/16) | `87.5%` (14/16) | **`100.0%`** | `87.5%` | **`100.0%`** | `81.3%` | `12.5%` | `6.3%` |
| **`bright_spots`** *(Localized spotlights, `32`)* | **`90.6%` (29/32)** | **`90.6%` (29/32)** | `87.5%` | `56.3%` | `56.3%` | `40.6%` | `46.9%` | `6.3%` |
| **`curved`** *(Bottles & cans, `49`)* | `85.7%` (42/49) | `81.6%` (40/49) | **`91.8%`** | `71.4%` | `51.0%` | `71.4%` | `32.7%` | `28.6%` |
| **`glare`** *(Specular reflection, `50`)* | `76.0%` (38/50) | `74.0%` (37/50) | **`82.0%`** | `64.0%` | `68.0%` | `56.0%` | `24.0%` | `18.0%` |
| **`blurred`** *(Defocus & motion blur, `42`)* | `73.8%` (31/42) | `71.4%` (30/42) | `73.8%` | **`81.0%`** | `69.0%` | `73.8%` | `33.3%` | `23.8%` |
| **`damaged`** *(Torn & occluded, `34`)* | **`70.6%` (24/34)** | `64.7%` (22/34) | `50.0%` | `26.5%` | `44.1%` | `29.4%` | `26.5%` | `2.9%` |

---

## 4. Suite C: Selected Optical-Physics Cliff Axes

| Optical Sweep Axis | **`qristal v0.2 Web`** | **Apple Vision** | **YOLOv8s-seg** | **WeChat CNN+SR** | **ZXing-C++ Full** | **`rqrr`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1–2. 3D Perspective Tilt (`0°..80°`, Dark + White `22`)** | **`21/22`** | `12/22` | **`22/22`** | `5/22` | `15/22` | `17/22` |
| **3. Sub-Nyquist Spatial Resolution (`px/module`, `11`)** | **`9/11`** | `6/11` | `8/11` | **`9/11`** | `7/11` | `4/11` |
| **4. Low-Light Poisson/Readout Noise SNR (`8`)** | **`6/8`** | **`6/8`** | `3/8` | `4/8` | `3/8` | `3/8` |
| **5. Radial Barrel Lens Distortion `|k1|` (`6`)** | **`6/6`** | `4/6` | `4/6` | `3/6` | `3/6` | `3/6` |
| **7. Partial Area Occlusion on EC-H (`8`)** | **`8/8`** | `5/8` | **`8/8`** | `6/8` | `6/8` | `5/8` |
| **8. Destroyed Finder Patterns (`k = 3 -> 1`, `8`)** | **`8/8`** | `1/8` | `1/8` | `1/8` | `1/8` | `1/8` |
| **11. Soft-LLR Specular Glints (`mid±38` on `t = 8`, `8`)** | **`8/8`** | `3/8` | `3/8` | `3/8` | `3/8` | `4/8` |
| **15. Zero-Finder All-3-Lost Lattice (`k = 0`, `4`)** | **`3/4`** | `0/4` | `0/4` | `0/4` | `0/4` | `0/4` |
| **16–18. Screen Moiré + Far-Field Tiny + Macro Shallow-DoF (`17`)** | **`17/17`** | `11/17` | `13/17` | `10/17` | `11/17` | `8/17` |
| **19. Full-Contrast Hard Bit Flips (`16↔246` on `t = 8`, `7` — Control)** | **`5/7`** | **`5/7`** | **`5/7`** | **`5/7`** | **`5/7`** | **`5/7`** |
| **20. High-Density `V16..V40` Tilt + Barrel (`6`)** | `3/6` | `0/6` | **`5/6`** | `0/6` | **`5/6`** | `0/6` |

### Key Analytical Takeaways
1. **Soft-Decision Coding Gain Verified (Axis 19 vs. Axis 11)**: On full-contrast hard bit flips (Axis 19, where corrupted modules carry zero analog reliability cue), every single tested engine stops at the exact algebraic hard-decision capacity cliff (`5/7` at `t = 8`). On soft specular glints (Axis 11, where residual contrast survives around `mid ± 38`), hard-decision decoders fail at `3/8..4/8` while `qristal`'s calibrated 5-tap LLR + `Chase-II / OSD-2` soft Reed-Solomon recovers **`8/8` (`100%`)**.
2. **Surviving Partial & Missing Finders (Axes 8 & 15, `boofcv/damaged`)**: Every external engine—including all 3 ML models—collapses to `1/8` (`0/4` on Axis 15) as soon as one or more `7x7` finder patterns are destroyed, whereas `qristal`'s single-finder local Golay locking, shoulder DLT + alignment closure, and `k = 0` Bragg lattice seeding solve **`8/8`** on Axis 8, **`3/4`** on Axis 15, and **`70.6%`** (`#1` overall) on `boofcv/damaged`.
