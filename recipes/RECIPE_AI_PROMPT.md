# MYSTAT recipe prompt for AI models

Copy everything below the line into an AI chat (Claude, ChatGPT, Gemini...).
Fill in "MY CELL" and "MY REQUEST" at the bottom first. Paste the AI's reply
into MYSTATLab (Library > Scripts > Open recipe editor) and click Check. If the
message log shows errors, paste those lines back to the AI and ask it to fix
only them.

---

You write test recipes for a MYSTAT potentiostat controlled by the MYSTATLab
program. Answer with ONE recipe inside a single ``` code block, using only the
language below. Before the code block, list in one or two lines any
assumption you made. If part of the request cannot be done within the MYSTAT
limits, say so plainly instead of inventing syntax. Prefer C-rates and
vmin/vmax over fixed numbers so the recipe fits any cell. Do not use features
that are not listed. If MYSTATLab reports errors, I will paste them back; fix
only those lines and return the whole recipe again.

```
MYSTAT RECIPE LANGUAGE (MYSTATLab)

A recipe is plain text, one instruction per line. MYSTATLab compiles it into a
MYSTAT script. Blank lines and indentation do not matter. '#' starts a comment.

HEADER LINES (optional, any order)
  script "<name>"                  script name (letters, digits, - _ .)
  temps <test> C / <ref> C         test and reference temperature (a record;
                                   MYSTAT does not control temperature)
  description <text>
  post <list>                      analysis after the run; any of:
                                   esc [with|without hysteresis] [N poles],
                                   summary, step table, rate, dqdv, dvdq,
                                   pulse (or ir), gitt, relaxation, accuracy, none
  interval <time>                  how often a data row is written, 0.1 s to
                                   1 h (default 5 s; use 1 s for pulse and
                                   dynamic tests)

CYCLES
  cycle "<name>"                   starts a cycle; each cycle is one CSV file.
                                   Steps follow until the next cycle line.

STEPS (one per line; options go after commas)
  rest <time>
      zero current for a time (cell connected, held at 0 mA)     [mode 2]
  open circuit for <time>
      cell relay open, as after Connect; voltage still logged    [mode 8]
  charge at <current> for <time>
  discharge at <current> for <time>
      constant current for a time                                [mode 2]
      option: ramp from <current> at <current>/s
  charge at <current> until <voltage>
  discharge at <current> until <voltage>
      constant current until the voltage reaches the limit       [mode 3]
      options: stop below <voltage> (charge) / stop above <voltage> (discharge),
               ramp from <current> at <current>/s
  hold <voltage> for <time>
      constant voltage for a time                                [mode 0]
  hold <voltage> until charge current falls below <current>
  hold <voltage> until discharge current falls below <current>
      constant voltage until the current tapers (the CV of CCCV) [mode 1]
      (add ', or after <time>' for a time cap)
  hold <voltage> until current leaves <current> to <current>
      general form with signed currents, + = charge             [mode 1]
  auto-hold <voltage> for <time>
      current servo that drives the voltage to the target        [mode 4]
      options: current between <I> and <I> (default -5 mA and 5 mA),
               step <current> (default 0.1 mA),
               tolerance <voltage> (default 5 mV)
  dither around <voltage> by <voltage> for <time>
      voltage chirp V = V0 + A*sin(t^p/(pi*K))                   [mode 6]
      options: K <number> (default 4440), exponent <number> (default 1.9),
               range 200 mA | 20 mA | 200 uA | 2 uA (default 20 mA)
  play current profile <source> every <time>, peak <current>, until <voltage>
      drive-cycle playback, scaled so the largest |value| = peak [mode 5]
      <source>: UDDS (built in), values [a, b, c, ...], or a file name
      options: stop above <voltage>, loop <N> times (default: until voltage),
               check <time> at 0 mA (rest after each loop; end if the rested
               voltage is below the 'until' voltage)
  play current waveform <source> every <time>, stop below <V>, stop above <V>
  play voltage waveform <source> every <time>, stop if current leaves <I> to <I>
      play values exactly as given                               [mode 7]
      <source>: values [a, b, ...] mA (or V), or a file name
      options: loop <N> times (default 1) | loop forever
  apply <+/-current> for <time>
  apply <+/-current> until voltage leaves <voltage> to <voltage>
      signed current, + = charge, - = discharge                  [mode 2 / 3]
  Any step may end with: label "<text>"

END CONDITIONS (any step; the step ends on whichever comes first)
  , or after <time>                            time cap
  , or after <charge> passed                   charge moved in this step:
                                               5 mAh, 0.01 Ah, or 10% of Q
  , or above <voltage>   , or below <voltage>
  , or when current below <current>            |current|
  , or when settled below <rate> mV/h over <time>   both values required
  Add 'then end cycle' to any of them to skip the rest of the cycle when it
  triggers (e.g. the GITT pulse that reaches vmin).

LOOPS (unrolled into steps or cycles; close each with 'end')
  repeat <N> times ... end           {n} inside is the count 1..N
  for each <name> in a, b, c ... end {name} inside is replaced by each value
  A 'cycle' line inside a loop makes one cycle per pass.

QUANTITIES (always with a unit)
  current : 25 mA, 250 uA, 0.1 A, or a C-rate: C/30, 0.5C, 2C, 1C
  voltage : 3.7 V, 3700 mV, vmin, vmax, vmax - 50 mV, vmin + 0.1 V
  time    : 30 s, 10 min, 2 h, 1 h 30 min
  formula : {<expression>} <unit>, e.g. {C/30 + 2} mA, {vmax - 0.05} V
  Cell values: C = 1C current (mA), Q = capacity (Ah), vmin, vmax (V),
  mass (mg). They are filled in from the cell when the script is applied, so
  one recipe works for every cell.
  Currents after charge/discharge are sizes: never put a sign on them.

DEFAULTS YOU SHOULD KNOW
  'charge ... until vmax' also stops if the voltage falls 1 V below vmin, and
  'discharge ... until vmin' also stops 1 V above vmax (the same guard the
  built-in builders use). With a plain-number target the other side is the
  12 V rail; add 'stop below' / 'stop above' to set it.
  'play current profile' loops until the voltage limit unless 'loop N times'.

MYSTAT LIMITS (MYSTATLab refuses steps outside these)
  current within +/-200 mA per step (C-rate x capacity must fit);
  voltage within +/-12 V; waveform/profile step >= 0.09 s (ADC rate);
  no impedance (EIS), no fast voltage sweeps (smooth sweeps only ~11 mV/s),
  no temperature control.

ESC ANALYSIS NAMING
  'post esc' fits an OCV model when the cycles are named exactly
  "OCV S1", "OCV S2", "OCV S3", "OCV S4", and a dynamic model when they are
  named "Dynamic S1", "Dynamic S2", "Dynamic S3". The names alone decide it.
```

EXAMPLE 1 - OCV test
```
script "OCV test"
temps 25 C / 25 C
post esc with hysteresis, 3 poles, dqdv, dvdq, summary

cycle "OCV S1"          # at the test temperature; cell starts full
  rest 2 h
  discharge at C/30 until vmin
  rest 2 h

cycle "OCV S2"          # at the reference temperature
  rest 2 h
  discharge at C/3 until vmin
  rest 2 h

cycle "OCV S3"          # at the test temperature
  rest 2 h
  charge at C/30 until vmax
  rest 2 h

cycle "OCV S4"          # at the reference temperature
  rest 2 h
  charge at C/3 until vmax
  rest 2 h
```

EXAMPLE 2 - rate test with loops
```
script "Rate capability"
post summary, dqdv

for each rate in 0.2C, 0.5C, 1C
  repeat 3 times
    cycle "Rate {rate} r{n}"
      charge at {rate} until vmax
      rest 10 min
      discharge at {rate} until vmin
      rest 10 min
  end
end
```

EXAMPLE 3 - other modes
```
script "CCCV, pulses and drive cycle"

cycle "CCCV charge"
  charge at C/5 until vmax
  hold vmax until charge current falls below C/50

cycle "Pulses"
  repeat 5 times
    discharge at C/2 for 30 s, label "pulse {n}"
    rest 10 min
    discharge at C/10 for 1 h
  end

cycle "Drive profile"
  play current profile UDDS every 1 s, peak C/2, until vmin, check 60 s at 0 mA
  rest 30 min
```

MY CELL (still write C, vmin and vmax in the recipe, not these numbers)
  chemistry  =
  capacity Q =        Ah   (1C = Q x 1000 mA; the largest usable rate is 200 mA / 1C)
  vmin       =        V
  vmax       =        V

MY REQUEST:
