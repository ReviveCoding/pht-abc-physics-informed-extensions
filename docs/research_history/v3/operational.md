# Fixed expiry under passive survival

For a fixed absolute horizon H and cost threshold c, survival alone changes the remaining risk to (F(H)-F(d))/(1-F(d)). Its decision margin has the same sign as F(H)-c-(1-c)F(d). With shared unnormalized evidence Z, use N_H-cZ-(1-c)N_d. Marginal numerators must share the same evidence mass.

Before execution choose a fixed deadline D<H. If an available lower bound L_H and upper bound U_D satisfy L_H-c-(1-c)U_D>0, the prepared decision remains positive for every surviving completion at d<=D. This does not require repeating the full posterior at every intervening time.

The certificate is invalidated by any change in posterior version, history version, future plan, horizon or cost threshold. A completion after D is rejected. Extending a deadline requires a new justified bound; replay never silently extends one.

The new experiment uses 300 independent finite laws of 48 atoms and exact rational mass arithmetic. It reports stale harmful switches, certified accepted switches, conservative declines and expired/state-change rejection. Completion-exact risk is an evaluator comparator. This is an algebra and protocol experiment, not a new field-data posterior, hardware timing result or real maintenance action.

Implementation: pht_abc_pinn_v3/operational.py. Tests include survival-induced decision reversal, shared-mass scaling invariance, all state version invalidations and expired completion rejection.
