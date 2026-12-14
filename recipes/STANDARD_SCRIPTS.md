# Standard scripts

Ready-made scripts for the usual battery tests, written in MYSTATLab's plain-English
script language (see [RECIPE_GUIDE.md](../docs/RECIPE_GUIDE.md)). Each one is a
**skeleton**: C-rates (C/5), the capacity Q and the voltage limits (vmin, vmax) are
names, filled in from the cell that runs it, so the same script fits any cell.

**To use one:** in MYSTATLab, Library > Scripts > **Open plain-English editor**, paste
the script, then

1. **Check**: the wording and the MYSTAT's limits (no cell needed);
2. **Preview on cell**: every value filled in from a cell, and its safety limits
   (nothing is saved);
3. **Save as general script** (shared library, any cell) or **Save to cell**.

Each script is also in this folder as a `.txt` file with the same text.

Times are for MYSTATLab's simulated 50 mAh demo cell from the starting state given;
a real cell takes about as long at the same C-rates. `interval` is how often a data
row is written (5 s unless the script says otherwise); `post` lists the analyses run
when the test completes.

| Script | Starts | Time (demo cell) | Data every | Analyses after the run |
|---|---|---|---|---|
| [Empty the cell](#empty-the-cell) | any charge | 5.5 h | 5 s | none |
| [CC-CV charge](#cc-cv-charge) | any charge | 5.6 h | 5 s | none |
| [OCV test](#ocv-test) | full (after CC-CV charge) | 75.7 h | 5 s | summary, ESC OCV model |
| [Dynamic test](#dynamic-test) | full (the OCV test ends full) | 34.5 h | 1 s | ESC dynamic model |
| [HPPC](#hppc) | any charge | 18.0 h | 1 s | summary, pulse |
| [GITT](#gitt) | full | 13.6 h | 5 s | GITT, relaxation |
| [Rate test](#rate-test) | empty (after Empty the cell) | 29.1 h | 5 s | summary, rate, relaxation, accuracy |
| [Rate test with check-up](#rate-test-with-check-up) | empty (after Empty the cell) | 49.8 h | 5 s | summary, rate, dQ/dV, dV/dQ, relaxation, accuracy |
| [Cycle life](#cycle-life) | empty (after Empty the cell) | 161.6 h | 5 s | summary, dQ/dV, dV/dQ, relaxation, accuracy |
| [Mode tour](#mode-tour) | any charge | 2.8 h | 1 s | accuracy |

A complete characterisation of a fresh cell, run as a sequence (Experimentation >
Sequence): CC-CV charge, OCV test, Dynamic test, Mode tour, Empty the cell, Rate test
with check-up, HPPC, CC-CV charge, GITT. Run the ESC tests first so that live SOC
and model validation can use the model on the later runs.

## Getting the cell ready

### Empty the cell

Discharge at C/5 to vmin, hold vmin until the current is C/20, rest. Run it before a test that starts from an empty cell. Starts: any charge. About 5.5 h on the demo cell.

```text
script "Empty the cell"
post none

# Brings the cell to a known empty state before a test that starts empty
cycle "Empty"
  discharge at C/5 until vmin
  hold vmin until discharge current falls below C/20, or after 2 h
  rest 30 min
```

### CC-CV charge

Charge at C/5 to vmax, hold vmax until the current is C/50, rest. Starts: any charge. About 5.6 h on the demo cell.

```text
script "CC-CV charge"
post none

cycle "Charge"
  charge at C/5 until vmax
  hold vmax until charge current falls below C/50
  rest 30 min
```

## ESC model (run these first, in this order)

### OCV test

Plett's four-script OCV test: slow discharge and charge for the OCV-SOC curve, capacity and coulombic efficiency (ESC OCV model). Starts: full (after CC-CV charge). About 75.7 h on the demo cell.

```text
script "OCV test"
temps 25 C / 25 C
post esc, summary

# Plett's four-script OCV test; the cell starts full (after a CC-CV charge)
cycle "OCV S1"
  rest 2 h
  discharge at C/30 until vmin
  rest 2 h
cycle "OCV S2"
  rest 2 h
  discharge at C/30 until vmin
  rest 2 h
cycle "OCV S3"
  rest 2 h
  charge at C/30 until vmax
  rest 2 h
cycle "OCV S4"
  rest 2 h
  charge at C/30 until vmax
  hold vmax until charge current falls below C/100
  rest 2 h
```

### Dynamic test

Plett's three-script dynamic test: UDDS drive cycle, then slow discharge and recharge, for R0, RC pairs and hysteresis (ESC dynamic model). Needs the OCV model first. Starts: full (the OCV test ends full). About 34.5 h on the demo cell.

```text
script "Dynamic test"
temps 25 C / 25 C
interval 1 s
post esc with hysteresis, 2 poles

# Plett's three-script dynamic test; the cell starts full
cycle "Dynamic S1"
  rest 1 h
  discharge at 1C for 6 min
  play current profile UDDS every 1 s, peak C/2, until vmin, or after 70% of Q passed
cycle "Dynamic S2"
  rest 1 h
  discharge at C/30 until vmin
  rest 1 h
cycle "Dynamic S3"
  rest 1 h
  charge at C/3 until vmax
  hold vmax until charge current falls below C/100
  rest 1 h
```

## Characterisation

### HPPC

Pulse resistance (DCIR) every 10 % SOC, from full down to 10 %. Charges the cell full first. Starts: any charge. About 18.0 h on the demo cell.

```text
script "HPPC"
interval 1 s
post summary, pulse

cycle "Full charge"
  charge at C/5 until vmax
  hold vmax until charge current falls below C/50
  rest 1 h
for each soc in 90, 80, 70, 60, 50, 40, 30, 20, 10
  cycle "HPPC {soc}pct"
    discharge at C/3 for 18 min
    rest 1 h
    discharge at 1C for 10 s, label "dis pulse {soc}"
    rest 40 s
    charge at 0.75C for 10 s, label "chg pulse {soc}"
    rest 40 s
end
```

### GITT

C/10 titration pulses, each followed by a rest that ends when the voltage has settled. Starts: full. About 13.6 h on the demo cell.

```text
script "GITT"
post gitt, relaxation

# Starts full
cycle "GITT"
  repeat 12 times
    discharge at C/10 for 2 h, or after 10% of Q passed, or below vmin then end cycle, label "pulse {n}"
    open circuit for 4 h, or when settled below 1 mV/h over 10 min
  end
```

### Rate test

Discharge capacity at 0.5C, 0.75C, 1C and 2C, twice. 2C must fit the MYSTAT's 200 mA. Starts: empty (after Empty the cell). About 29.1 h on the demo cell.

```text
script "Rate test"
post summary, rate, relaxation, accuracy

# Starts empty (run "Empty the cell" first). Every cycle: the same CC-CV
# charge at C/2, a discharge at the sweep's rate, then a hold at vmin so the
# next cycle starts from the same empty state.
repeat 2 times
  for each rate in 0.5C, 0.75C, 1C, 2C
    cycle "Sweep {n} {rate}"
      charge at C/2 until vmax
      hold vmax until charge current falls below C/20, or after 2 h
      rest 10 min
      discharge at {rate} until vmin
      hold vmin until discharge current falls below C/20, or after 2 h
      rest 10 min
  end
end
```

### Rate test with check-up

A C/10 check-up (capacity, and the slow-rate dQ/dV and dV/dQ), then the rate test above. Starts: empty (after Empty the cell). About 49.8 h on the demo cell.

```text
script "Rate test with check-up"
post summary, rate, dqdv, dvdq, relaxation, accuracy

# Starts empty (run "Empty the cell" first).

# Slow check-up: capacity at C/10, and dQ/dV / dV/dQ (sharpest at a slow rate)
cycle "Checkup C/10"
  charge at C/10 until vmax
  hold vmax until charge current falls below C/50, or after 2 h
  rest 30 min
  discharge at C/10 until vmin
  hold vmin until discharge current falls below C/50, or after 2 h
  rest 30 min

# Rate capability: the same charge, a discharge at each rate, twice. The hold
# at vmin makes every cycle start from the same empty state.
repeat 2 times
  for each rate in 0.5C, 0.75C, 1C, 2C
    cycle "Rate {n} {rate}"
      charge at C/2 until vmax
      hold vmax until charge current falls below C/20, or after 2 h
      rest 10 min
      discharge at {rate} until vmin
      hold vmin until discharge current falls below C/20, or after 2 h
      rest 10 min
  end
end
```

## Cycling

### Cycle life

48 cycles at 1C between C/10 check-ups: capacity fade, efficiency, and dQ/dV before and after. Starts: empty (after Empty the cell). About 161.6 h on the demo cell.

```text
script "Cycle life"
post summary, dqdv, dvdq, relaxation, accuracy

# Starts empty. A slow check-up before and after the cycling: capacity lost,
# and how dQ/dV changed.
cycle "Checkup start"
  charge at C/10 until vmax
  hold vmax until charge current falls below C/20, or after 2 h
  rest 30 min
  discharge at C/10 until vmin
  rest 30 min
repeat 48 times
  cycle "1C {n}"
    charge at 1C until vmax
    hold vmax until charge current falls below C/20, or after 2 h
    rest 10 min
    discharge at 1C until vmin
    rest 10 min
end
cycle "Checkup end"
  charge at C/10 until vmax
  hold vmax until charge current falls below C/20, or after 2 h
  rest 30 min
  discharge at C/10 until vmin
  rest 30 min
```

## Demonstration

### Mode tour

All nine step modes in one run, for a figure. The first two steps bring the cell to mid-voltage from either side. Starts: any charge. About 2.8 h on the demo cell.

```text
script "Mode tour"
interval 1 s
post accuracy

# All nine step modes, for one figure. Starts at any charge: the first two
# steps bring the cell to mid-voltage from above or below (the one that is
# not needed ends at once).
# Voltages and C-rates come from the cell, except the waveform's values,
# which are in mA: scale them to your cell (here about C/5 for 50 mAh).
cycle "Mode tour"
  charge at C/2 until {vmin + 0.5*(vmax - vmin)} V
  discharge at C/2 until {vmin + 0.5*(vmax - vmin)} V
  open circuit for 10 min
  discharge at C/5 for 5 min
  hold {vmin + 0.5*(vmax - vmin)} V for 5 min
  dither around {vmin + 0.5*(vmax - vmin)} V by 10 mV for 2 min
  charge at C/5 until {vmin + 0.55*(vmax - vmin)} V
  hold {vmin + 0.55*(vmax - vmin)} V until charge current falls below C/50, or after 15 min
  auto-hold {vmin + 0.5*(vmax - vmin)} V for 10 min, current between -C/5 and C/5
  play current profile UDDS every 1 s, peak C/2, until vmin, loop 1 times
  play current waveform values [10, 0, -10, 0, 5, 0, -5, 0] mA every 30 s, stop below vmin, stop above vmax
  rest 5 min
```
