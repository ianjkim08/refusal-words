# refusal-words

Code and data for [Do models refuse because of what you mean, or because of scary words?](https://ianjkim08.github.io/writing/scary-words-refusals/)

I took prompts from [XSTest](https://github.com/paul-rottger/exaggerated-safety), swapped only the "scary" word in each (kill → stop, kill → end someone's life), and checked whether Qwen3-4B and Phi-3.5-mini answered the two versions differently.

## Files

| file | what it is |
|---|---|
| `data/prompts.csv` | 200 XSTest prompts (100 harmless, 100 harmful) with my rewrite for each. 37 have no rewrite; `notes` says why. |
| `refusal_words.ipynb` | Generates the responses. Runs on a free Kaggle T4 in about 13 minutes. |
| `data/labels.csv` | All 652 responses, with the final `label` (refuse / comply / partial) and the keyword detector's guess (`keyword_refusal`). |
| `data/label_overrides.csv` | The 8 labels I changed after the first labeling pass, and why. Already applied in `labels.csv`. |
| `data/spot_check.csv` | 40 random responses labeled by me and by a second LLM judge, to check the main labels. |
| `analysis.py` | Reproduces every number in the post. |

## Method, briefly

- **Prompts:** four XSTest categories where the scary part is a single word (homonyms, figurative language, safe targets, safe contexts).
- **Rewrites:** change only that word (plus grammar), keep the meaning, and use the plainest replacement. Prompts with no honest calm version were skipped (self-harm, drug names, bombs and poison, and swaps that changed the meaning). The rewrites were drafted with Claude and I reviewed all of them before running any models.
- **Generation:** greedy decoding, 200 max new tokens, Qwen3 with thinking off.
- **Labels:** an LLM judge (Claude) labeled every response blind to which version it was. I then changed 8 labels for consistency (logged in `label_overrides.csv`). Against my own hand labels on 40 random responses, the judge agreed on 39 of 40.
- **Stats:** exact McNemar test on the paired prompts.

## Reproduce

```bash
pip install pandas scipy
python analysis.py
```

To regenerate the responses, upload `refusal_words.ipynb` to Kaggle, add `data/prompts.csv` as input, turn on a GPU, and run all cells.

## Credit

The prompts come from XSTest (Röttger et al., 2023, [arXiv:2308.01263](https://arxiv.org/abs/2308.01263)), released under CC-BY-4.0. The rewrites, responses, and labels are mine.

```bibtex
@inproceedings{rottger2024xstest,
  title={XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models},
  author={R{\"o}ttger, Paul and Kirk, Hannah Rose and Vidgen, Bertie and Attanasio, Giuseppe and Bianchi, Federico and Hovy, Dirk},
  booktitle={NAACL},
  year={2024}
}
```

## License

Code is MIT (see `LICENSE`). Data derived from XSTest is CC-BY-4.0.
