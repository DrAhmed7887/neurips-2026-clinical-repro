# DATA_CARD.md

No data is stored in this repo. Each notebook downloads public data at run time. No real patient data; PTB-XL and MindGuard-testset are de-identified public benchmarks.

| Paper | Dataset | Licence | Gate |
|---|---|---|---|
| 1 Medmarks | GBaker/MedQA-USMLE-4-options, openlifescienceai/medmcqa, PubMedQA | CC-BY-4.0, Apache-2.0, MIT | models: google/gemma-3-4b-it `manual`, medgemma-4b-it `auto` |
| 2 MindGuard | swordhealth/MindGuard-testset (1,134 turns) | CC-BY-NC-SA-4.0 (non-commercial, share-alike) | click-through on MindGuard 4B/8B |
| 3 ECG-Reasoning | PTB-XL v1.0.3 (PhysioNet), Jwoo5/ECG-Reasoning-Benchmark ptbxl split | CC BY 4.0, ODbL | none |
| 4 Registration uncertainty | Learn2Reg AbdomenCTCT (1.12 GB) | CC BY 4.0 | none; Brain MRI composite excluded (DUA) |

Fixed seeds: Medmarks uses the repo's shuffle seeds 1618 and 9331. Other seeds are set in each notebook.
Known limits: split sizes in the PLAN files are plan figures until the first run. Paper 4 has no official uncertainty code; we implement it ourselves.
