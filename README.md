# management-control-models

Analytical models for management accounting and control, implemented in Python
with closed-form results checked against numerical optimisation.

The repository covers two classic questions of management control.

| Module | Question | Main results reproduced |
|---|---|---|
| `mcm.agency` | How strongly should a manager be rewarded on noisy performance measures? | LEN incentive weights for several correlated measures, agency cost, informativeness principle, relative performance evaluation |
| `mcm.transfer_pricing` | Which transfer price leads two profit-maximising divisions to the decision that is best for the firm? | marginal cost pricing reaches the first best, full cost plus markup distorts the traded quantity, market-based pricing with an external market, transfer price chosen by headquarters as a bilevel problem |

## Incentive contracts in the LEN model

The agent chooses effort at cost `c e²/2`, the principal values effort at `b`,
and `k` performance measures `y = m e + ε`, `ε ~ N(0, Σ)` are contractible. With
a linear contract and CARA utility, the optimal weights solve

```
(m mᵀ / c + r Σ) v* = (b / c) m
```

```python
from mcm import LENModel

model = LENModel(b=10, c=1, r=1, m=[1.0, 0.0], sigma=[[4.0, 1.5], [1.5, 1.0]])
model.optimal_weights()      # array([ 3.636, -5.455])
model.agency_cost()
```

The second measure says nothing about effort, but because its noise is
correlated with the first, it receives a negative weight and filters out common
noise. This is relative performance evaluation.

## Transfer pricing

An upstream division with convex cost supplies a downstream division that faces
linear demand. Headquarters sets the transfer price rule and the divisions then
optimise their own profit.

```python
from mcm import Firm, compare_rules

for row in compare_rules(Firm(a=100, b=1, c_d=10, c_u=1, f_u=200)):
    print(row["rule"], round(row["quantity"], 2), f'{row["efficiency"]:.1%}')
```

```
marginal cost                  30.0   100.0%
optimal fixed price (bilevel)  30.0   100.0%
full cost (+0%)                33.62   98.3%
full cost (+25%)               31.24   99.8%
full cost (+50%)               28.96   99.9%
```

With convex costs, average cost lies below marginal cost, so full cost pricing
without a markup leads to over-production; a markup can partly offset this but
does not reach the first best in general.

## Run

```bash
pip install -e ".[dev]"
pytest
python examples/run_examples.py
```

## Possible extensions

* private information of the divisions and negotiated transfer prices
* multi-period incentive contracts and earnings management
* budgeting and capacity allocation under uncertainty as stochastic programs

## Licence

MIT
