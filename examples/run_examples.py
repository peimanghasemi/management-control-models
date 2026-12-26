"""Print the main results of both models.

    python examples/run_examples.py
"""

import numpy as np

from mcm import Firm, LENModel, compare_rules, value_of_additional_measure

print("Incentive weights in the LEN model")
print("noise variance | weight on measure | effort | agency cost")
for s2 in (0.5, 1, 2, 4, 8):
    m = LENModel(b=10, c=1, r=1, m=[1.0], sigma=[[s2]])
    v = m.optimal_weights()
    print(f"{s2:14.1f} | {v[0]:17.3f} | {m.effort(v):6.3f} | {m.agency_cost():11.3f}")

model = LENModel(b=10, c=1, r=1, m=[1.0, 0.0], sigma=np.array([[4.0, 1.5], [1.5, 1.0]]))
print("\nRelative performance evaluation with a correlated, uninformative measure")
print("weights:", np.round(model.optimal_weights(), 3),
      "| value of the second measure:", round(value_of_additional_measure(model, [0]), 3))

print("\nTransfer pricing rules (a=100, b=1, c_D=10, c_U=1, fixed cost 200)")
print(f"{'rule':32s} {'quantity':>9s} {'price':>8s} {'firm profit':>12s} {'efficiency':>11s}")
for row in compare_rules(Firm(f_u=200), markups=(0.0, 0.25, 0.5)):
    print(f"{row['rule']:32s} {row['quantity']:9.2f} {row['transfer_price']:8.2f} "
          f"{row['firm_profit']:12.2f} {row['efficiency']:11.1%}")
