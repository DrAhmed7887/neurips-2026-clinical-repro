# Paper 4 Prior-Code & License Verification Log (`arXiv:2509.23355`)

- **Search date:** 2026-11-30
- **Target paper:** Lin Tian, Xiaoling Hu, Juan Eugenio Iglesias, *"Uncertainty Estimation for Pretrained Medical Image Registration Models via Transformation Equivariance"*, `arXiv:2509.23355` (`v1`: 2025-09-27; `v2`: 2026-01-31), OpenReview ID `vcFcWZeEEC`.
- **Objective:** (1) Verify whether any official or third-party open-source implementation of `2509.23355`'s test-time transformation-equivariance uncertainty estimation exists as of `2026-11-30`; (2) Verify exact license terms for `uncbiag/uniGradICON` and Learn2Reg Abdomen CT-CT (`AbdomenCTCT`).

---

## 1. Prior-Code Search Log (2026-11-30)

### 1.1 Queries & Endpoints Checked

| Source | Query / URL Checked | Outcome / HTTP Status | Findings |
|---|---|---|---|
| Web Search (Google/Vertex grounding) | `"2509.23355" OR "vcFcWZeEEC" registration uncertainty` | Returned paper metadata | Identified `arXiv:2509.23355` (*Uncertainty Estimation for Pretrained Medical Image Registration Models via Transformation Equivariance*, Tian et al.). |
| Web Search (Google/Vertex grounding) | `"transformation-equivariance" OR "test-time" "registration" "uncertainty" "uniGradICON" OR "2509.23355" github` | Returned NeurIPS/author/OpenReview links | Surfaced official code URL `https://github.com/lintian-a/PlugUQ-registration` alongside backbone repo `https://github.com/uncbiag/uniGradICON`. |
| arXiv Abstract (`v2` landing) | `https://arxiv.org/abs/2509.23355` | HTTP 200 | Title, authors, dates (`v1` 2025-09-27, `v2` 2026-01-31) verified. No GitHub/code URL in abstract or comments snippet checked. |
| arXiv `v1` Landing | `https://arxiv.org/abs/2509.23355v1` | HTTP 200 | Confirmed `v1` submission date 27 Sep 2025, `v2` 31 Jan 2026. |
| arXiv `v2` HTML | `https://arxiv.org/html/2509.23355v2` | HTTP 200 | Regex scan for `github`/`gitlab`/`huggingface`/`lintian`/`PlugUQ`/`repository` returned only LaTeXML footer links and text stating pretrained backbones were obtained from their official GitHub repositories. No uncertainty code repo linked. |
| GitHub Repo (`lintian-a/PlugUQ-registration`) | `https://github.com/lintian-a/PlugUQ-registration` & `https://api.github.com/repos/lintian-a/PlugUQ-registration` | HTTP 200 | **Empty placeholder repo.** `created_at`: `2026-11-04T08:13:39Z`, `pushed_at`: `2026-11-04T08:13:41Z`, `updated_at`: `2026-11-04T08:13:45Z`, `size`: `0`, `description`: `null`, `license`: `null`, `default_branch`: `main`. |
| GitHub Repo Tree & Commits (`PlugUQ-registration`) | `.../git/trees/main?recursive=1`, `.../branches`, `.../commits`, `raw.../main/README.md` | HTTP 200 | Single branch `main`, single commit `1ea6d1360e23582ae0f663c58e39033617f21ff4` (`2026-11-04T08:13:41Z` by Lin Tian). Tree contains **1 file only**: `README.md` (21 bytes). Verbatim content: `# PlugUQ-registration`. No code, scripts, weights, or license. |
| GitHub Repo Search API | `https://api.github.com/search/repositories?q=2509.23355` | HTTP 200 | `total_count: 0` (no repositories matching `2509.23355`). |
| GitHub Repo Search API | `https://api.github.com/search/repositories?q=PlugUQ` | HTTP 200 | `total_count: 1` (`lintian-a/PlugUQ-registration` only). |
| GitHub Code Search API | `https://api.github.com/search/code?q=repo:uncbiag/uniGradICON+uncertainty` | HTTP 401 | Unauthenticated GitHub code search requires authentication (`"message": "Requires authentication"`). |
| `uncbiag/uniGradICON` Branches & Commits | `https://api.github.com/repos/uncbiag/uniGradICON/branches` & `.../commits?per_page=15` | HTTP 200 | 21 branches (`main`, `dev`, `feat-add-finetuning`, `feat-add-cmd-compute-jacobian`, `unicarl`, etc.). Latest commits on `main` through `2026-10-15T01:43:00Z` (PR #62, `Build 1.0.6`). No uncertainty-estimation branch or commit present. |
| OpenReview API | `https://api2.openreview.net/notes?id=vcFcWZeEEC` | HTTP 403 | Returned `ChallengeRequiredError` (`Challenge verification required (2026-11-30-18812989)`), blocking unauthenticated API scrape. |
| Hugging Face Papers | `https://huggingface.co/papers/2509.23355` | HTTP 404 | Page does not exist (`404 – Hugging Face`). |
| Hugging Face Models API | `https://huggingface.co/api/models?search=PlugUQ` & `?search=2509.23355` | HTTP 200 | Both returned `[]` (no models found). |

### 1.2 Prior-Code Conclusion
As of **2026-11-30**, **no usable open-source implementation** (official or third-party) of `arXiv:2509.23355`'s test-time transformation-equivariance uncertainty estimation framework is publicly available. Although the first author created `https://github.com/lintian-a/PlugUQ-registration` on `2026-11-04`, the repository contains only a 21-byte `README.md` (`# PlugUQ-registration`) and zero source code. A clean-room re-implementation from the paper is therefore required and justified for ReScience C.

---

## 2. License Verification

### 2.1 `uncbiag/uniGradICON` License vs `setup.cfg` Mismatch

Checked directly on `main` (`https://github.com/uncbiag/uniGradICON`, latest commit checked `2026-10-15T01:43:00Z`):

1. **`LICENSE` file** (`https://raw.githubusercontent.com/uncbiag/uniGradICON/main/LICENSE`):
   Verbatim header and appendix:
   ```text
                                    Apache License
                              Version 2.0, January 2004
                           http://www.apache.org/licenses/
   ```
   ```text
      Copyright [yyyy] [name of copyright owner]

      Licensed under the Apache License, Version 2.0 (the "License");
      you may not use this file except in compliance with the License.
      You may obtain a copy of the License at

          http://www.apache.org/licenses/LICENSE-2.0
   ```

2. **`setup.cfg`** (`https://raw.githubusercontent.com/uncbiag/uniGradICON/main/setup.cfg`):
   Verbatim `[metadata]` excerpt:
   ```ini
   [metadata]
   name = unigradicon
   version = 1.0.6
   author = Lin Tian
   author_email = lintian@cs.unc.edu
   description = a foundation model for medical image registration
   long_description = file: README.md
   long_description_content_type = text/markdown
   url = https://github.com/uncbiag/uniGradICON
   project_urls =
       Bug Tracker = https://github.com/uncbiag/uniGradICON
   classifiers =
       Programming Language :: Python :: 3
       License :: OSI Approved :: MIT License
       Operating System :: POSIX :: Linux
   ```

3. **Assessment:**
   - Verified mismatch: the repository `LICENSE` file (and GitHub repository metadata) specifies **Apache License 2.0**, whereas `setup.cfg` (PyPI package metadata for `unigradicon==1.0.6`) lists the Trove classifier `License :: OSI Approved :: MIT License`.
   - Both Apache-2.0 and MIT are permissive open-source licenses compatible with ReScience C publication and Hugging Face Space deployment.
   - **Compliance action:** Follow the stricter **Apache-2.0** requirements (retain the upstream `LICENSE`/copyright notices, document any modified files if any are vendored, and prefer installing `unigradicon` as an unmodified dependency) and explicitly note the `LICENSE` (Apache-2.0) vs `setup.cfg` (MIT) upstream mismatch in the reproduction documentation.

### 2.2 Learn2Reg Abdomen CT-CT (`AbdomenCTCT`) License

1. **Sources checked:**
   - Web search: `"Learn2Reg" "Abdomen CT" OR "AbdomenCTCT" license "CC-BY-4.0" OR "CC BY 4.0"`
   - Learn2Reg dataset page: `https://learn2reg.grand-challenge.org/Datasets/`
   - Local plan reference: `04-reg-uncertainty/PLAN-reg-uncertainty.md` (`Learn2Reg Abdomen CT-CT (30 train volumes) | CC BY 4.0 | 1.12 GB zip | yes, no login (Luebeck Nextcloud link)`).

2. **Verbatim excerpt from `https://learn2reg.grand-challenge.org/Datasets/` (`#abdomen-ct-ct` and license links on page):**
   > `<p><a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>  </p>`
   > `<p><a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>  </p>`
   > `id="abdomen-ct-ct">Abdomen CT-CT`
   > `**Number of cases:**Training: 30, Test: 20`
   > `**Citation**: Xu, Zhoubing et al. Evaluation of six registration methods for the human abdomen on clinically acquired CT, IEEE Transactions on Biomedical Engineering, 63 (8), pages=1563-1572, 2016`

3. **Assessment & Derived-Artifact Permissions:**
   - Learn2Reg challenge datasets/benchmarks are published under **CC BY 4.0** (with individual source datasets on the Learn2Reg Datasets page carrying `CC BY 4.0` or `CC BY 3.0`, and `Abdomen CT-CT` originating from the BCV/Synapse abdominal CT benchmark of Xu et al. 2016).
   - Under **CC BY 4.0** (`https://creativecommons.org/licenses/by/4.0/`), users are free to **Share** (copy and redistribute) and **Adapt** (remix, transform, and build upon the material for any purpose), which covers derived artifacts such as registration deformation fields, uncertainty maps, summary plots, and evaluation metrics, **provided** appropriate credit/attribution is given, a link to the license is included, and any changes made are indicated.
   - **Caveat / Hygiene:** The Luebeck Nextcloud `.zip` archive was not downloaded in this read-only search pass, so any `README`/`LICENSE` file bundled inside the zip was not inspected directly. To minimize redistribution ambiguity and storage footprint, the HF Space should fetch the dataset from the official Learn2Reg download link at runtime (or publish only derived metrics, evaluation logs, and uncertainty visualizations with full attribution to Learn2Reg and Xu et al. 2016) rather than re-hosting raw CT volumes.
