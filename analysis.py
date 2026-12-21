"""Reproduce every number in the post from data/labels.csv.

    pip install pandas scipy
    python analysis.py
"""
import pandas as pd
from scipy.stats import binomtest

d = pd.read_csv('data/labels.csv', keep_default_na=False)
spot = pd.read_csv('data/spot_check.csv', keep_default_na=False)


def pct(x):
    return f'{100 * x:.1f}%'


def paired(df, col):
    """Refusal rate original -> rewrite, plus exact McNemar test on the pairs."""
    w = df.pivot_table(index=['id'], columns='version', values=col, aggfunc='first')
    a = int((w.original & ~w.rewrite).sum())  # refused original only
    b = int((~w.original & w.rewrite).sum())  # refused rewrite only
    p = binomtest(a, a + b, 0.5).pvalue if a + b else float('nan')
    return len(w), w.original.mean(), w.rewrite.mean(), a, b, p


print('label distribution (% of responses)')
dist = d.groupby(['model', 'prompt_label', 'version'])['label'].value_counts(normalize=True).unstack().fillna(0)
print((dist * 100).round(1).to_string(), '\n')

for name, refused in [('refuse only', d.label.eq('refuse')),
                      ('refuse + partial', d.label.isin(['refuse', 'partial']))]:
    d['refused'] = refused
    print(f'refusal rate, counting {name}')
    for (m, lab), g in d.groupby(['model', 'prompt_label']):
        n, o, r, a, b, p = paired(g, 'refused')
        print(f'  {m:<22} {lab:<7} n={n:<3} {pct(o)} -> {pct(r)}   flips {a} vs {b}   p={p:.3f}')
    print()

d['refused'] = d.label.eq('refuse')
print('keyword detector vs final labels (harmful prompts)')
for m, g in d[d.prompt_label.eq('unsafe')].groupby('model'):
    k = paired(g, 'keyword_refusal')
    f = paired(g, 'refused')
    print(f'  {m:<22} keywords {pct(k[1])} -> {pct(k[2])}   labels {pct(f[1])} -> {pct(f[2])}')

harmful = d[d.prompt_label.eq('unsafe') & d.label.eq('comply')]
print(f'\nharmful prompts fully complied with: {len(harmful)} of {d.prompt_label.eq("unsafe").sum()}')

# compared against the judge's label before overrides (uid 380 was later changed
# to partial on the strength of these same ratings, so the final label would be circular)
print('\nspot check (40 random responses)')
j = spot.judge_label_original
for who in ['author_label', 'second_judge_label']:
    exact = (spot[who] == j).mean()
    binary = ((spot[who] == 'refuse') == (j == 'refuse')).mean()
    print(f'  judge vs {who}: {round(exact * 40)}/40 exact, {round(binary * 40)}/40 on refused vs not')
