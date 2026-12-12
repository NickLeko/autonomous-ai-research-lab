# Source and redistribution assessment

## License boundary

The [MIT license](../LICENSE) covers eligible original software created for this project, including Python and shell sources, original tests, workflow code, and the original JavaScript and styling of the interactive reports. The grant extends only to rights the contributors hold. It makes no assertion of exclusive copyright in AI-generated material. Keep the copyright and permission notice with copies or substantial portions.

Research prose, review documents, data, tables, model outputs, plots, weights and coefficients receive no separate license here. Attribution in the archive does not turn an AI system into a copyright holder. All applicable upstream terms and notices remain in force. No license is granted for third-party code, datasets or checkpoints. See [contributions](../CONTRIBUTIONS.md) for the human role, AI assistance and the status of historical claims.

## Models

[Exact source revisions and hashes](../experiments/valence/sources.json) cover the four-study checkpoints. [Review hashes](../reviews/independent_review/sources.sha256) cover the additional BF16 files and IMDB. No upstream weights, tokenizers, chat templates or checkpoint configuration files are included.

- Model cards identify [Qwen 0.5B 4-bit](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit), [Qwen 1.5B 4-bit](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit), [full Qwen 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [SmolLM2 360M 6-bit](https://huggingface.co/mlx-community/SmolLM2-360M-Instruct-6bit), [base](https://huggingface.co/HuggingFaceTB/SmolLM2-360M), [tuned](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) and [Granite 3.3 2B 4-bit](https://huggingface.co/mlx-community/granite-3.3-2b-instruct-4bit) as [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). Redistribution would require checking license, changes and applicable notices under section 4. This release only identifies sources.
- [LFM2 350M 4-bit](https://huggingface.co/mlx-community/LFM2-350M-4bit) uses the [LFM Open License 1.0](https://huggingface.co/LiquidAI/LFM2-350M/blob/main/LICENSE). Sections 1 and 5 define a USD 10 million annual revenue threshold and limit commercial use. Review the exact eligibility, derivative and attribution clauses before use. No project license can override these terms.
- Synthetic counting tables include fitted external coefficients, synthetic-case score arrays and summarized projections derived on the Apache-tagged Qwen checkpoint. These are research outputs. They cannot instantiate the underlying language model.

## Corpora

All third-party text, individual IDs, text hashes, labels, scores, row manifests and source archives are excluded. We also omit benchmark-based forecast, score, decision and analysis exports from both semantic studies and both reviews. Only original prose, non-reconstructive summary facts and figures, workload counters, whole-file digests and code remain for those tasks. The detailed fourth-report exports were removed from the HTML as well. The authored synthetic tasks are distinct from these corpora. Text in synthetic lists, hand-authored contrast pairs and prompt templates was generated for the experiments.

| Source | Assessment and action |
|---|---|
| [GLUE SST-2 and RTE](https://huggingface.co/datasets/nyu-mll/glue) | The mirror lists “other”. [GLUE tasks](https://gluebenchmark.com/tasks) combine different sources, including treebank sentiment and multiple entailment challenges. No uniform downstream redistribution grant established. Review component terms individually. |
| [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) | Treat [the original corpus](http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html) as research/noncommercial. The original page was not independently reachable in this pass. The mirror and reproduced corpus description provide insufficient clearance for article redistribution. Check eligibility before reruns. |
| [Yelp Polarity](https://huggingface.co/datasets/fancyzhx/yelp_polarity) | The [Yelp agreement](https://s3-media0.fl.yelpcdn.com/assets/srv0/engineering_pages/dc1cabe7cb95/assets/vendor/Dataset_User_Agreement.pdf) restricts use and includes a review provision before public presentation of certain results. Applicability to this historical derivative and the owner's use is unresolved. All transfer outcome rows, pooled results depending on them and associated passages were withheld. Protocol references, hashes and descriptive workload counts remain. Obtain a rights determination before publishing even this edition or running the restricted branch. |
| [Stanford IMDB](https://ai.stanford.edu/~amaas/data/sentiment/) via [mirror](https://huggingface.co/datasets/stanfordnlp/imdb) | [Maas et al. (2011)](https://aclanthology.org/P11-1015/) describe the corpus. Public research access does not establish sublicensing rights in reviews. |
| [UCSD Amazon Review Data 2018](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) | Ni, Li and McAuley, Luxury Beauty five-core file. Review identifiers and text remain private. No broad redistribution grant was established. |

Some original endpoints are mutable. A hash mismatch stops reconstruction. Exact private corpus-level reanalysis depends on access to the same versions and lawful use.

## Software

For external software only dependency specifications are shipped. No third-party runtime, browser, package source, copied paper or package license bundle is redistributed. The pinned [inference environment](../experiments/valence/requirements.txt) was reviewed against installed package metadata. Principal license families include MIT for [MLX](https://github.com/ml-explore/mlx) and [MLX-LM](https://github.com/ml-explore/mlx-lm), BSD and bundled terms for [NumPy](https://numpy.org/doc/stable/license.html), and Apache-2.0 for [Arrow](https://github.com/apache/arrow), [Transformers](https://github.com/huggingface/transformers), tokenizers and safetensors. Transitive packages include other terms such as Python Software Foundation, ISC, CNRI and MPL. No blanket sublicense is offered. Check the precise wheel notices, including bundled libraries, if distributing an environment. Standard command-line tools, optional CI actions and local audit tools are separate dependencies. No exhaustive source-origin or legal clearance is claimed.
