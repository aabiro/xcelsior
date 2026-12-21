# A fake packet (a test fixture: every figure in it is invented)

Hosts withdraw from {{knob:payout_minimum_micros|cad}}, and a host's first
withdrawal waits {{knob:payout_first_hold_s|days}} days. The platform keeps
{{knob:take_rate_bp|pct}} of each rental. Fake GPU A rents on demand at
{{rate:standard:Fake GPU A:24:PCIe|cad}} per hour, and Fake GPU B at
{{rate:standard:Fake GPU B:80:SXM:hf|cad}}. The smallest top-up is
{{knob:min_credit_purchase_micros|cad}}.

{{unbuilt}}A pro tier would rent Fake GPU A at {{rate:pro:Fake GPU A:24:PCIe|cad}}, and Reserved and Queue pricing are planned.{{/unbuilt}}

{{retired}}Spot rentals, which could be preempted, are gone.{{/retired}}

{{off}}At the top ladder level the take would be {{knob:take_ladder_bp.zenith|pct}}.{{/off}}

The secure multiplier is {{knob:multipliers_bp.secure|pct|unbuilt}}.
