# EPBench source, corpus provenance, and license research

Verified by primary-source HTTP requests on 2026-12-04 UTC. Scope: Huet, Ben Houidi, and Rossi, arXiv:2501.13121; the three local `data_ep/*/sample_corpus.json` files. No credentials or private services were used. This report and the two evidence files below are the only intended filesystem changes.

## Findings for packaging

**The official source repository is MIT licensed; the separately released dataset is designated CC0 1.0 in the publisher-deposited DOI metadata.** The dataset permission conclusion does not depend on assuming that a software license automatically covers generated narratives. All 59 local chapter `text` values were found verbatim in the corresponding official short-book data. Their JSON packaging differs from the upstream representation.

For narrative text obtained from this CC0 release, copying, modifying, and redistributing it, including incorporating narrative phrases into derived datasets, is consistent with the CC0 designation insofar as the depositor holds the relevant rights. CC0 does not impose an attribution, share-alike, or noncommercial condition. Academic citation and transparent provenance are still appropriate. This conclusion is a reading of the recorded dedication, not a finding about every possible third-party right in each phrase. A derived dataset can contain separately authored contributions; describe its upstream portions as CC0 rather than treating an MIT code license as the narrative license. [S4–S6]

For upstream code or associated documentation copied in whole or substantial part, MIT requires including its copyright and permission notice. Preserve the full downloaded MIT license for such copies. The exact upstream copyright line is:

> Copyright (c) 2024-2025 Zied Ben Houidi and Alexis Huet (Huawei Technologies France)

MIT does not require adding Rossi to that copyright line; the paper citation credits all three authors. The repository README supplies an academic citation, but that is distinct from MIT's legal notice condition. [S2–S3]

The paper itself has a CC BY 4.0 notice on arXiv. That article license should not be substituted for the separate dataset's CC0 metadata or the repository's MIT terms. [S1, S3, S5]

## Saved evidence, ready for the release package

- `github_release_v2/third_party/EPBench_MIT_LICENSE.txt`: exact upstream MIT LICENSE bytes from the pinned commit. 1,121 bytes; SHA-256 `ea1abbc5e947bbb1d0c8256fa54edb3d8b755d50d69377207b8838aa60cec9cf`. Source: https://raw.githubusercontent.com/ahstat/episodic-memory-benchmark/892b22af097d4389d4f1b9cd47b5c51fdacd9bef/LICENSE
- `github_release_v2/third_party/EPBench_DATA_CC0_DOI_METADATA.json`: exact DataCite API response for version 1 of the dataset DOI, including creators, title, landing URL, and `rightsList`. 6,892 bytes; SHA-256 `09517779802386d732ade0d00648caf284a25129874c76d85113647494f21b35`. Source: https://api.datacite.org/dois/10.6084/m9.figshare.28244480.v1

The second file is a saved rights-metadata record, **not a downloaded copy of the CC0 legal instrument**. The official Creative Commons legalcode endpoint returned HTTP 403 here, so no file is misrepresented as its legal text. The recorded legalcode URL is https://creativecommons.org/publicdomain/zero/1.0/legalcode .

Suggested provenance wording for the parent package (not inserted into any other file by this research):

> This dataset includes narrative text adapted from the episodic-memory benchmark of Alexis Huet, Zied Ben Houidi, and Dario Rossi, “Episodic Memories Generation and Evaluation Benchmark for Large Language Models” (ICLR 2025; arXiv:2501.13121). Upstream data release: https://doi.org/10.6084/m9.figshare.28244480.v1 (CC0 1.0, according to its DOI metadata). The local chapter records repackage upstream narrative text; downstream transformations and newly authored material should be documented separately. Upstream code: https://github.com/ahstat/episodic-memory-benchmark (MIT; see the preserved upstream license for copied code).

This wording is recommended provenance, not a claim that CC0 legally requires attribution. [S2–S5]

## Official-source chain and pinned revision

1. The arXiv abstract metadata identifies the title and authors: Alexis Huet, Zied Ben Houidi (metadata displays “Houidi, Zied Ben”), and Dario Rossi. The paper HTML bibliography explicitly links “Code and Data for Episodic Memories Generation and Evaluation Benchmark for Large Language Models” to `https://github.com/ahstat/episodic-memory-benchmark`. This establishes the repository from the paper rather than a name-based search. [S1]
2. The GitHub repository page exposed default branch `main` and current OID **`892b22af097d4389d4f1b9cd47b5c51fdacd9bef`**. LICENSE and README were fetched at that immutable SHA. This is the revision inspected during this research, not a claim that it was the paper-time revision. [S2–S3]
3. The pinned README identifies the project as “The Tulving Episodic Memory Benchmark,” links arXiv:2501.13121, states “MIT License,” and directs users to **https://doi.org/10.6084/m9.figshare.28244480** for generated documents, QA pairs, and model evaluation data. It explicitly gives the unpacked directories `epbench/data/Udefault_Sdefault_seed0`, `UdefaultOrdered_Sdefault_seed0`, `Unews_Snews_seed1`, and `Uscifi_Sscifi_seed2`. [S2]
4. DataCite's registered metadata for both the concept DOI and `.v1` identifies the same three creators and the corresponding paper dataset. Both have `rightsList` containing `rights: "Creative Commons Zero v1.0 Universal"`, `rightsIdentifier: "cc0-1.0"`, `rightsIdentifierScheme: "SPDX"`, and `rightsUri: "https://creativecommons.org/publicdomain/zero/1.0/legalcode"`. The metadata description links back to the same GitHub repository. The downloaded archive comparison is pinned to version 1. [S4–S5]

## Corpus comparison: completed bounded download

Official version-1 archive endpoint: **https://ndownloader.figshare.com/articles/28244480/versions/1**. One complete download succeeded in approximately 53 seconds. It was processed entirely in memory and was not extracted to the workspace.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| HTTP response ZIP, `28244480.zip` | 151,053,874 | `637a24d026d3f8fd79e454a00b84c8a117930b832ed2b6d16c8ec78abb8d0146` |
| Sole contained file, `episodic-memory-benchmark-data.zip` | 151,053,670 | `037418cbe40e46a5fe03926cf91194f9cf923850b6a0cd585ef0c0fbc89424c2` |

The inner ZIP has 72,279 members. The scan found no member named `sample_corpus.json`, and no member whose path contained `license` or `readme`. The official short narratives are JSON **strings** in `books/.../book.json`; local samples are JSON **lists** of chapter objects with `title` and `text`. Consequently local file hashes cannot equal the corresponding upstream `book.json` file hashes. [S6; direct archive inspection]

| Local path relative to `evaluation/` | Bytes | Chapters | SHA-256 of exact local file bytes |
| --- | ---: | ---: | --- |
| `data_ep/Udefault_Sdefault_seed0/sample_corpus.json` | 52,181 | 19 | `f1f338143ddc418dcb6d01e0b8b0fdfc2f19bd0b43616d7d3d82f346e3afb1cd` |
| `data_ep/Unews_Snews_seed1/sample_corpus.json` | 41,683 | 20 | `65f41291a49e36d0c9405ae3c9db7e8b5e95c5a0a28b2cd007523157f4d5d5f2` |
| `data_ep/Uscifi_Sscifi_seed2/sample_corpus.json` | 50,611 | 20 | `e8e243547a853fcebbd322c5bf65c91f1e6eb8b30338f19c3a2803428f8ae42a` |

All archive member paths below start with `episodic-memory-benchmark/epbench/data/`:

| Variant | Official short-book member suffix | Bytes | SHA-256 of upstream member bytes | Exact local text matches |
| --- | --- | ---: | --- | ---: |
| Default | `Udefault_Sdefault_seed0/books/model_claude-3-5-sonnet-20240620_itermax_10_Idefault_nbchapters_19_nbtokens_10397/book.json` | 51,054 | `95b71880b7ffab7d1e6c2dbeb525a62f385e87cedbd27dd9ed6c0dbe9d0b361d` | 19/19 |
| News | `Unews_Snews_seed1/books/model_claude-3-5-sonnet-20241022_itermax_10_Idefault_nbchapters_20_nbtokens_6935/book.json` | 40,496 | `b6a960663617d63e6324475f3c372f8fec1b222ce40ac615cd899db866126e44` | 20/20 |
| Sci-fi | `Uscifi_Sscifi_seed2/books/model_claude-3-5-sonnet-20241022_itermax_10_Idefault_nbchapters_20_nbtokens_8962/book.json` | 49,424 | `2c3d74685c3310c7f002ae6a0546b3741e96b5cfee5f30bcea4bd8bece46e01d` | 20/20 |

Comparison method: `json.loads()` each local file and official book member, then evaluate `record['text'] in official_book_string` for every local record. **No whitespace, punctuation, case, or Unicode normalization was applied.** All local chapter texts, including their `Chapter N` heading, passed exact substring comparison. This establishes verbatim narrative reuse. It does not by itself prove chapter order, no omitted upstream passages, unique matches, or exact equality after reserialization. A separate attempt to redownload and check whole-book equality timed out after 85 seconds; no result from that attempt is asserted. The archive was not retained, so further checks would require another download. [S6; local read-only comparison]

At the pinned GitHub commit, direct raw requests for all three `epbench/data/<variant>/sample_corpus.json` paths returned HTTP 404. The repository's `epbench` tree lists `experiments`, `plots`, and `src`, and `.gitignore` ignores `*.json`, `*.parquet`, and `*.csv`. The corpus source is the separate Figshare release, not verified files at those GitHub paths. [S7]

## Rights interpretation and limits

| Material/action | Evidence-backed treatment | Attribution/notice duty |
| --- | --- | --- |
| Copied upstream repository code or substantial documentation | MIT, per pinned LICENSE | Include upstream copyright and permission notice; preserving full LICENSE is straightforward. [S3] |
| Released narrative dataset, including verified local chapter text | CC0 1.0 designation in versioned DOI metadata | CC0 carries no attribution condition; cite authors, paper, DOI, and transformations as scholarly provenance. [S5] |
| Narrative phrases retained in a derived corpus | Covered by the dataset dedication to the extent the depositor controls those rights | No MIT notice requirement arises solely from copying CC0 narrative text. Preserve provenance and separately identify copied code if any. [S3, S5] |
| New downstream narrative, questions, or annotations | Not evaluated by this upstream-only investigation | Their own provenance and rights need separate consideration. |
| Text/figures copied from the article | arXiv displays CC BY 4.0 for the article | Follow that article's attribution terms; do not infer CC BY for the separate corpus. [S1] |

The publisher-deposited DOI rights record is strong primary evidence for the data release's intended license. It is not proof that the depositor owns every third-party right, that all model output is copyrightable, or that every short phrase creates a derivative work. CC0 cannot grant rights its affirmer does not hold; trademark, patent, privacy/publicity, and other third-party issues are not resolved by the metadata. These limits are especially relevant to a claim that every possible derived phrase is unconditionally cleared. No such claim is made here.

The generated corpus is described as synthetic in the authors' README, which labels its World News example fictional and lists Claude/GPT generation models. This supports describing the texts as synthetic, but is not a substitute for reviewing any applicable generation-provider contract; such contracts and the downstream derived dataset were outside scope. [S2]

## Exact primary-source URLs

- **S1 — Paper identity, article license, and official repository link:** https://arxiv.org/abs/2501.13121 ; https://arxiv.org/html/2501.13121v1 . The official repository appears in the paper bibliography as the authors' “Code and Data” entry.
- **S2 — Pinned project README and data instructions:** https://raw.githubusercontent.com/ahstat/episodic-memory-benchmark/892b22af097d4389d4f1b9cd47b5c51fdacd9bef/README.md . Human-readable pinned revision: https://github.com/ahstat/episodic-memory-benchmark/tree/892b22af097d4389d4f1b9cd47b5c51fdacd9bef . Default branch/OID discovery: https://github.com/ahstat/episodic-memory-benchmark .
- **S3 — Pinned MIT license:** https://raw.githubusercontent.com/ahstat/episodic-memory-benchmark/892b22af097d4389d4f1b9cd47b5c51fdacd9bef/LICENSE .
- **S4 — Dataset concept DOI metadata and landing page:** https://api.datacite.org/dois/10.6084/m9.figshare.28244480 ; https://doi.org/10.6084/m9.figshare.28244480 .
- **S5 — Versioned dataset DOI metadata:** https://api.datacite.org/dois/10.6084/m9.figshare.28244480.v1 ; https://doi.org/10.6084/m9.figshare.28244480.v1 . Recorded landing URL: https://figshare.com/articles/dataset/Data_related_to_the_paper_Episodic_Memories_Generation_and_Evaluation_Benchmark_for_Large_Language_Models_/28244480/1 . CC0 instrument referenced by that metadata: https://creativecommons.org/publicdomain/zero/1.0/legalcode .
- **S6 — Successfully downloaded versioned archive:** https://ndownloader.figshare.com/articles/28244480/versions/1 . Internal member paths and SHA-256 values are recorded above; an archive member is not a separately verified HTTP URL.
- **S7 — GitHub data absence and ignore configuration:** https://github.com/ahstat/episodic-memory-benchmark/tree/892b22af097d4389d4f1b9cd47b5c51fdacd9bef/epbench ; https://raw.githubusercontent.com/ahstat/episodic-memory-benchmark/892b22af097d4389d4f1b9cd47b5c51fdacd9bef/.gitignore . Raw 404s: https://raw.githubusercontent.com/ahstat/episodic-memory-benchmark/892b22af097d4389d4f1b9cd47b5c51fdacd9bef/epbench/data/Udefault_Sdefault_seed0/sample_corpus.json ; https://raw.githubusercontent.com/ahstat/episodic-memory-benchmark/892b22af097d4389d4f1b9cd47b5c51fdacd9bef/epbench/data/Unews_Snews_seed1/sample_corpus.json ; https://raw.githubusercontent.com/ahstat/episodic-memory-benchmark/892b22af097d4389d4f1b9cd47b5c51fdacd9bef/epbench/data/Uscifi_Sscifi_seed2/sample_corpus.json .

Access limitations: unauthenticated GitHub API requests were rate limited (403), so SHA discovery used GitHub's first-party HTML and immutable raw URLs. Figshare API endpoints returned 403; Figshare landing pages returned empty WAF challenge responses, and `figshare.com/ndownloader/...` also returned an empty challenge response. The alternate official `ndownloader.figshare.com` archive endpoint worked. DataCite DOI registry responses supplied the verified CC0 record. Creative Commons legalcode requests returned 403. No upstream Git history audit, exhaustive rights clearance, or downstream derived-corpus phrase-by-phrase comparison was performed.
