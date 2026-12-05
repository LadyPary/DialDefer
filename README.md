# DialDefer: A Framework for Detecting and Mitigating LLM Dialogic Deference

[![Project page](https://img.shields.io/badge/Project%20page-ladypary.github.io%2FDialDefer-2563eb)](https://ladypary.github.io/DialDefer/)
[![ACL 2026](https://img.shields.io/badge/ACL%202026-Main%20Conference-1e293b)](https://aclanthology.org/2026.acl-long.2067/)
[![WiML @ NeurIPS 2026](https://img.shields.io/badge/WiML-NeurIPS%202026-7c3aed)](https://neurips.cc/virtual/2026/loc/atlanta/157978)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

### 👉 **[ladypary.github.io/DialDefer](https://ladypary.github.io/DialDefer/)**: video, interactive game, leaderboard and findings

<p align="center">
  <a href="https://ladypary.github.io/DialDefer/"><img src="docs/static/videos/dialdefer_poster.jpg" alt="DialDefer overview video: click to open the project page" width="720"/></a>
</p>

> **TL;DR:** LLMs judge the same claim differently when it is said by a speaker in a conversation (“Is Speaker 2 correct?”) than when it is a plain statement (“Is this statement correct?”). Depending on the model and topic, they swing from over-accepting speakers to over-rejecting them. Average accuracy hides this, so we measure it with the **Dialogic Deference Score (DDS)**. Telling the model that no humans are involved helps.

📄 **Paper:** [ACL Anthology](https://aclanthology.org/2026.acl-long.2067/) ([PDF](https://aclanthology.org/2026.acl-long.2067.pdf))  
📌 **Also presented** as a poster at the Amazon Trusted AI Symposium 2026  
🌱 **Where this started:** [From Fact to Judgment](https://aclanthology.org/2026.iwsds-1.21/) (IWSDS 2026 workshop)

The project page has the up-to-date results, including models added after the paper (Claude Opus 5.5 and Nova Lite). This repository holds the code, data and raw results.

---

## 📁 Repository structure

```
DialDefer/
├── code/
│   ├── common/                   # API client (OpenAI/OpenRouter + Anthropic) and JSONL utilities
│   ├── benchmark/                # C1/C2 experiments on the 9-dataset benchmark
│   │   ├── bench_run_experiment.py   # experiment runner
│   │   ├── bench_analyzer.py         # accuracy and DDS analysis
│   │   ├── bench_prompts.py          # C1 (statement) / C2 (conversation) prompts
│   │   └── paraphrase_ablation/      # prompt-paraphrase ablation
│   ├── benchmark_data_creation/  # truthify_*.py converters for the 9 source datasets
│   ├── aio/                      # r/AmIOverreacting experiments, incl. mitigation prompts
│   ├── aio_data_creation/        # r/AIO transcription, cleaning and filtering
│   ├── taxonomy/                 # flip extraction and failure-mode analysis
│   └── fine_tuning_and_inference/  # SFT / DPO mitigation notebooks
├── dataset/
│   ├── benchmark_data/           # unified benchmark
│   └── aio/                      # r/AIO dataset
├── results/                      # model outputs and analysis summaries
└── docs/                         # project page (GitHub Pages) and video source
```

---

## 📖 Citation

```bibtex
@inproceedings{rabbani-etal-2026-dialdefer,
    title = "{D}ial{D}efer: A Framework for Detecting and Mitigating {LLM} Dialogic Deference",
    author = {Rabbani, Parisa  and
      Sahoo, Priyam  and
      Mathew, Ruben  and
      Mondal, Aishee  and
      Ketharaman, Harshita  and
      Bozdag, Nimet Beyza  and
      Hakkani-T{\"u}r, Dilek},
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.2067/",
    doi = "10.18653/v1/2026.acl-long.2067",
    pages = "44630--44671",
    ISBN = "979-8-89176-390-6"
}
```

The earlier workshop paper:

```bibtex
@inproceedings{rabbani-etal-2026-fact,
    title = "From Fact to Judgment: Investigating the Impact of Task Framing on {LLM} Conviction in Dialogue Systems",
    author = "Rabbani, Parisa  and
      Bozdag, Nimet Beyza  and
      Hakkani-Tur, Dilek",
    editor = "Riccardi, Giuseppe  and
      Mousavi, Seyed Mahed  and
      Torres, Maria Ines  and
      Yoshino, Koichiro  and
      Callejas, Zoraida  and
      Chowdhury, Shammur Absar  and
      Chen, Yun-Nung  and
      Bechet, Frederic  and
      Gustafson, Joakim  and
      Damnati, G{\'e}raldine  and
      Papangelis, Alex  and
      D{'}Haro, Luis Fernando  and
      Mendon{\c{c}}a, John  and
      Bernardi, Raffaella  and
      Hakkani-Tur, Dilek  and
      Di Fabbrizio, Giuseppe {''}Pino{''}  and
      Kawahara, Tatsuya  and
      Alam, Firoj  and
      Tur, Gokhan  and
      Johnston, Michael",
    booktitle = "Proceedings of the 16th International Workshop on Spoken Dialogue System Technology",
    month = feb,
    year = "2026",
    address = "Trento, Italy",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.iwsds-1.21/",
    pages = "193--204"
}
```
