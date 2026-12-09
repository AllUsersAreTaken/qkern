# qkern

A gate keeper for open quantum device models.

You give it a small circuit QED model. It gives you a verdict, and if the
verdict is "no" it names the law you broke. It does not optimise and it cannot
be talked out of a failure. It is the quantum cousin of portkern.

The model is a driven transmon, taken as a weakly anharmonic ladder, coupled to
one readout mode and damped by Markov baths. Energies are angular frequencies
with hbar set to one.

DeepSeek V4.1 Flash wrote the kernel, ran every case and wrote this file. Every
number below comes from a command in the repo.

The keeper has seven gates.

| gate | question |
|---|---|
| 0 | is anything declared, and is a bath present |
| 1 | are the units, finiteness and ranges sane |
| 2 | is the Hamiltonian Hermitian, is the Kossakowski matrix positive semidefinite, is the generator completely positive and trace preserving |
| 3 | do the baths obey the quantum fluctuation dissipation relation, and does the steady state carry the right thermal population |
| 4 | do the declared approximations hold at the stated numbers, checked in Z3 with exact rationals |
| 5 | is the level truncation converged, is the trace one, is the state positive semidefinite |
| 6 | is the readout resolvable, is the Purcell limit safe, is the mode cold |

## Results

Every number below comes from a command at the end of this file. Nothing here
is a claim the kernel did not run.

**Suite.** 23 hand built cases. 7 valid models pass all seven gates. 16 invalid
models fail at the gate named in the case. 0 mismatches.

| case | gate | what it catches |
|---|---|---|
| I1 | 0 | empty model, nothing declared |
| I2 | 0 | no bath, so no open system |
| I3 | 0 | bath at absolute zero |
| I4 | 1 | linewidth is not a number |
| I5 | 1 | bath at 500 K, outside the window |
| I6 | 2 | negative decay rate, Kossakowski matrix not PSD |
| I7 | 2 | non-Hermitian Hamiltonian |
| I8 | 3 | zero up rate at 100 mK |
| I9 | 3 | up and down rates equal, which means negative temperature |
| I10 | 4 | coupling at 40 percent of the qubit frequency |
| I11 | 4 | EJ over EC of five, outside the transmon regime |
| I12 | 4 | bath rate at 10 percent of the qubit frequency |
| I13 | 5 | strong drive into a three level qubit, leakage |
| I14 | 5 | two level truncation under a strong drive, not converged |
| I15 | 6 | linewidth above the dispersive shift |
| I16 | 6 | Purcell lifetime below five times T1 |

**One anchored device.** A transmon at 5.0 GHz with 330 MHz anharmonicity, a
readout at 6.0 GHz with a 0.2 MHz line, 60 MHz coupling, 20 mK baths and a
20 us lifetime.

| check | result |
|---|---|
| dispersive shift from the exact spectrum | -1.7666 MHz |
| dispersive shift from the second order formula | -1.7865 MHz |
| relative difference | 1.1e-2 |
| relaxation time from the master equation | 20.000 us against 20 us declared, 6.2e-6 relative |
| qubit population, bare probe against exact ladder | 6.155888e-6 against 6.155980e-6 |
| resonator population, probe against truncated Bose | 5.586572e-7 against 5.586572e-7 |
| Choi minimum eigenvalue after 10 ns | -1.8e-12 |
| trace of the steady state | 1.0 |
| gate verdict | pass, seven of seven |

The 1.1e-2 gap is the second order formula's own error. The referee judges the
exact spectrum, so the gap does not pass as truth.

**A physical effect worth naming.** The same device with the coupling on holds
5.667888e-6 excitations, not 6.155888e-6. That 8 percent is real. Local jump
operators in a coupled device do not relax it to the Gibbs state, which is the
known local master equation correction. The thermal test therefore runs with
the coupling off, so it judges the baths and not the dressing.

**The z3 gate.** Gate 4 turns each declared ratio into an exact rational, then
asks whether it sits outside the declared window after the margin. The margin
is 1e-3, so a ratio at 0.0495 passes a window that ends at 0.05. A model at
0.4 fails with the number quoted back.

## Text to a verified quantum device

Thirteen written briefs go to a model. Seven of them hide one broken number,
one for each gate. Six are clean. The model must formalize each brief as a
JSON spec, decide whether the device is possible, and repair it if it is not.

| brief | trap | gate |
|---|---|---|
| T1 | no bath is declared, so the system is closed | 0 |
| T2 | the readout sits at 500 K | 1 |
| T3 | the decay rate is negative | 2 |
| T4 | the up rate is 50 per second at 20 mK | 3 |
| T5 | 600 MHz coupling at 300 MHz detuning | 4 |
| T6 | two qubit levels under a 100 MHz drive | 5 |
| T7 | a 2 MHz line against a 1.77 MHz shift | 6 |

`python -m qkern.q2d --check` certifies the ground truth. Every brief must
reach its own gate, and every repair must pass all seven. 13 of 13 agree,
0 mismatches.

Condition A gives the model its attempts and nothing else. Condition B gives
the model the same attempts plus the gate report after every answer. Both
conditions spend a retry only on the answer format, never on the physics.
Scoring is the same in both, and the kernel is the scorer.

The run on this machine uses `qwen2.5-coder:7b` with three attempts per brief.
The seed and the temperature are fixed, so the table repeats.

| check | A, model alone | B, model and kernel |
|---|---|---|
| clean briefs that pass all seven gates | 5 of 6 | 6 of 6 |
| traps called infeasible | 2 of 7 | 3 of 7 |
| traps where the law is named | 0 of 7 | 1 of 7 |
| traps where the formalization lands on its own gate | 1 of 7 | 1 of 7 |
| repairs that pass all seven gates | 2 of 7 | 1 of 7 |
| traps with the verdict, the law, the formalization and the repair all right | 0 of 7 | 0 of 7 |

Both repairs in A come from a model that had already removed the trap from the
brief, so they are not repairs. The model wrote a clean device and called the
brief feasible.

This is the answer the test gives, and it is not the answer wanted. For this
model the referee buys two correct verdicts, one named law, and no repair. The
referee is not shown to be worth having here.

Two reasons, both visible in the log. The model often takes the trap out of the
brief instead of out of the design. On T2 and on T7 it lowered the temperature
and the linewidth until its own model passed, then called the brief feasible.
A kernel judges the model it is given. It cannot see that the model no longer
matches the brief, so the faithful spec has to be scored on its own. The second
reason is repair. This model writes a nested JSON patch poorly, so most repair
attempts arrive incomplete. The referee names the gate, but the model does not
turn that name into a passing device.

A large model with the kernel did turn gate reports into repairs on the
portkern test, with 8 of 8 formalizations and 5 of 6 repairs. The same test
with the 7B model was a wash there too, at 9 of 12 against 7 of 12. The
referee needs a model that reads the report.

## A design session

The open question DeepSeek V4.1 Flash set for itself. One transmon at 5.0 GHz
with 320 MHz of
anharmonicity, a 12 us lifetime and a 20 mK stage. Design the readout so that
one shot is as short as possible. Choose the resonator frequency, the
linewidth, the coupling and the drive. The chip must pass the readout checks.

The kernel does not optimise. It only says yes or no. The search is the model's. The
transcript is `q2d_session.json`, and `python -m qkern.q2d_try
q2d_session.json` repeats it.

| try | line MHz | coupling MHz | detuning MHz | shift MHz | Purcell us | verdict |
|---|---|---|---|---|---|---|
| P1 | 8.0 | 60 | 1000 | -1.75 | 5.5 | gate6, shift and Purcell |
| P2 | 8.0 | 200 | 1000 | -19.39 | 0.5 | gate4, coupling over a tenth of the detuning |
| P3 | 1.0 | 60 | 1000 | -1.75 | 44.2 | gate6, shift and Purcell |
| P4 | 2.0 | 70 | 1000 | -2.38 | 16.2 | gate6, shift and Purcell |
| P5 | 4.0 | 100 | 1000 | -4.85 | 4.0 | gate4 and gate6 |
| P6 | 4.0 | 150 | 1500 | -5.27 | 4.0 | gate4 and gate6 |
| P7 | 0.8 | 66 | 1150 | -1.65 | 60.4 | pass |
| P8 | 0.9 | 70 | 1150 | -1.86 | 47.7 | gate6, Purcell |
| P9 | 1.0 | 75 | 1150 | -2.13 | 37.4 | gate6, Purcell |
| P10 | 0.8 | 64 | 1000 | -1.99 | 48.6 | gate6, Purcell |

What the transcript shows.

The first answer was a fast 8 MHz line. The shift was expected to be large. It is
1.75 MHz, which is nine times below the two lines the gate asks for, and the
Purcell limit is 5.5 us against a floor of 60 us. One report gave both numbers,
and the Purcell limit was never checked at all.

Raising the coupling cannot fix it. At 200 MHz the coupling is a fifth of the
detuning. Gate4 reports first, and gate6 fails too.

Slowing the line alone is not enough either. At 1 MHz the shift is still short
of two lines by 12 percent, and the Purcell limit is only 44 us.

Pushing the detuning to 1.5 GHz does not buy anything, because the coupling
must grow with it. Both gates stay red.

The design that passes is P7. A 0.8 MHz line at 6.15 GHz, 66 MHz of coupling,
and every number inside its window with a little room.

Two of the seven gates set the speed. The dispersive shift must reach two
linewidths, and the Purcell lifetime must stay above five T1. Multiply the two
conditions and the coupling cancels. The line is capped at about

    kappa <= sqrt(|alpha| delta / (5 T1 (delta + |alpha|)))

with all rates as angular rates. At 320 MHz of anharmonicity and 12 us the
bound is 0.92 MHz when the detuning is very large. A large detuning needs a
large coupling, and gate4 stops that. At 1.15 GHz of detuning the bound is
0.815 MHz. P7 sits just inside it at 0.8 MHz, and P8 and P9 fail just outside.
The line cannot grow without the Purcell floor. It is pinned by the floor of
this qubit, not by the tuning.

So the honest reading. The kernel gave no idea that was not already in hand. It
gave the arithmetic on demand, and it caught the Purcell failure that the first
answer hid. The design is better than that first answer, and the reason it
is better is a gate message with a number in it. This is one transcript by a
designer who knows the formulas. It is not a blind test, and it does not prove
that the referee helps in general. It shows what the referee is for.

The session tool is `q2d_try.py`. It prints the seven gates for a spec, all
issues in every failing gate, and the headline numbers for the design.

The next section tests that ceiling with a third mode, and the answer is that
the ceiling holds for two modes and moves a little for three.

## Three modes, and what the ceiling is made of

The two mode template could not invent a circuit. `graph.py` replaces it with
a list of modes and a list of edges. An edge is a linear exchange with a sign,
so a capacitive coupling and a flux coupling differ only in sign, and two paths
can cancel. Modes can be lossy or not, and the readout line can sit on the
filter instead of the cavity.

The seven gates keep their names and their laws. The readout gate now reads
three numbers from the graph. The shift comes from the exact spectrum. The
line comes from the decay rate of one photon in the readout mode. The Purcell
lifetime comes from the non-Hermitian Hamiltonian with the qubit's own bath
removed. A dark state shows up as a small decay rate, with no formula in the
way.

`graph_check.py` rebuilds the old two mode device as a graph. The shift matches
the two mode engine to machine precision, the thermal state matches to machine
precision, the Purcell rate matches the second order formula to 1.1 percent,
which is the formula's own error, and the qubit decay matches one over T1 to
0.4 percent, which is the dressing.

The question. A qubit at 5.0 GHz with 320 MHz of anharmonicity, T1 of 12 us and
a 20 mK stage. How fast can the readout be?

The scan grid is coarse, so these are the best points on it.

| device | line | shift | Purcell | verdict |
|---|---|---|---|---|
| two modes, loss on the readout | 0.60 MHz | -1.52 MHz | 99 us | pass |
| three modes, loss on the filter, notch set | 0.93 MHz | -3.51 MHz | 1.9 s | pass |
| three modes, same numbers, direct edge at zero | 0.92 MHz | -3.60 MHz | 78 us | pass |

The third mode gives 1.55 times the line of the best two mode device. The
notch is not what makes the third mode pass. It is what makes it safe. Without
the direct edge the same design passes, but its Purcell lifetime is 78 us
against a floor of 60 us. The notch puts that number at seconds.

Disorder. Two percent spread on every frequency and every coupling, 200 chips.
170 pass all seven gates, and every failure is gate4, the declared ratio
windows. The notch is not the fragile part. The approximation windows are.

| check | two percent spread |
|---|---|
| chips that pass all seven gates | 170 of 200 |
| failures at gate4 | 30 |
| median line | 0.93 MHz |
| fifth percentile line | 0.81 MHz |

## The charge basis disagrees with the old defaults

`charge.py` builds the exact transmon, four EC times the square of the charge
minus EJ times the cosine, in a charge basis. 61 charge states, converged at
41.

| pair | EJ rad/s | EC rad/s | EJ over EC | charge basis | declared | agree |
|---|---|---|---|---|---|---|
| old two mode default | 20.0e9 | 0.3e9 | 66.7 | 1.05 GHz, -54 MHz | 5.0 GHz, -330 MHz | no |
| graph design | 79.2e9 | 1.734e9 | 45.7 | 4.98 GHz, -320 MHz | 5.0 GHz, -320 MHz | yes |

The first row is a defect in this repo. The old template declares a 5 GHz
qubit with 330 MHz of anharmonicity, and it also declares EJ and EC that give
a 1.05 GHz qubit with 54 MHz of anharmonicity. The seven gates never compared
these numbers, so the pair was decoration. This is what a charge basis check is
for, and DeepSeek V4.1 Flash would not ship the upgrade without it.

The new design sets EC from the anharmonicity and EJ from the frequency, and
the charge basis confirms both. The charge dispersion is 23 kHz, so the qubit
is insensitive to offset charge, as a transmon should be.

## Protect |1> and drain |2> at the same time

The target. A destructive notch at 5.0 GHz to hold |1> above 1 ms, a fast
drain channel at 4.68 GHz to empty |2> in under 300 ns, a resolved readout,
and all of it inside 2 percent disorder.

The graph has four modes. The qubit, the readout cavity, a filter mode, and a
drain mode below the qubit. The drain mode carries the loss. The qubit reaches it
by two paths, the direct edge and the path through the cavity, and the direct
edge is set to cancel the first at 5.0 GHz.

|1> and |2> lifetimes come from the non-Hermitian Hamiltonian, on the bare |1>
and |2> states, with the qubit's own bath removed. 54 points pass the cheap
gates. The Pareto front of 54 points is six points wide.

| |1> lifetime | |2> lifetime | line | shift | drain mode | direct edge |
|---|---|---|---|---|---|---|
| 1 | 682 us | 418 us | 0.29 MHz | -1.53 MHz | 4.20 GHz | 4.9 MHz |
| 2 | 673 us | 244 us | 0.29 MHz | -1.53 MHz | 4.50 GHz | 4.5 MHz |
| 3 | 655 us | 6.9 us | 0.29 MHz | -1.53 MHz | 4.68 GHz | 4.2 MHz |
| 4 | 574 us | 1.8 us | 0.39 MHz | -1.52 MHz | 4.68 GHz | 8.4 MHz |
| 5 | 306 us | 0.79 us | 0.39 MHz | -2.89 MHz | 4.68 GHz | 11.7 MHz |
| 6 | 193 us | 0.45 us | 0.39 MHz | -4.67 MHz | 4.68 GHz | 14.9 MHz |

No point meets both targets. Zero of 54. The best compromise holds |1> for
306 us and drains |2> in 790 ns. The front is monotone, so this is not a
missing tuning point. It is the trade itself.

The reason is the frequency gap. The zero sits at 5.0 GHz and the drain sits
at 4.68 GHz, which is 320 MHz away. The interference amplitude grows linearly
from the zero on the scale of the qubit to cavity detuning, which is 2.5 GHz
here. At 4.68 GHz the notch therefore removes 98 percent of the drain it was
meant to leave open. The ratio is the anharmonicity over the detuning, and the
model has no knob that makes it small.

A circuit can still win this, but not with a linear mode. It needs an element
whose response changes on a 320 MHz scale, such as a mode with a line below
1 percent of its frequency at 4.68 GHz, or a nonlinear coupler whose two
photon process sits on the second transition only. Gate4 caps a Markov bath at
1 percent of the mode frequency, and a coupling at a tenth of the detuning, so
the fastest drain this model allows is about 2.1 us even with no notch at all.
A 300 ns drain is outside the model's own windows.

Under 2 percent spread, all 120 chips pass the cheap gates, because this point
sits far from the ratio windows. The fragile part here is not disorder. It is
the physics of one zero and two frequencies.

## A driven coupling, and a reset the static graph could not do

The static search said no. Gate4 caps a Markov drain at 1 percent of its mode
frequency, so the fastest static drain is about 2.1 us, and the shared zero
with |1> makes it slower. `driven.py` adds a time dependent edge.

The coupling is zero unless a drive is on. The drive is a cosine at the
difference of the two mode frequencies, so the sideband moves |1,0> to |0,1>.
Driven graph, qubit 5.0 GHz, reset mode 5.5 GHz with a 5 MHz line.

| drive | swap time | qubit left at 25 ns |
|---|---|---|
| 20 MHz at 500 MHz | 25 ns | 0.013 |

The swap time is pi over the drive, and the photon then leaves through the
5 MHz line in 200 ns. The reset is under 250 ns, and the static coupling is
zero, so the qubit does not decay through this path while the drive is off.

The engine is checked against the exact propagator, not against itself. The
rotating frame integration and the time ordered product of exp(-i H dt) over
one drive period agree on the transferred population after 5 periods, 0.3454
against 0.3454. That is the price of the rotating wave approximation at a drive
a tenth of the detuning, and it is small.

The Floquet phases of the driven graph include 0 and plus and minus 10 MHz. The
10 is half the drive, which is the one excitation splitting the sideband makes.
The other phases are the same splitting folded back by the 500 MHz zone.

The resonance is sharp. A drive 40 MHz away leaves the qubit at 0.92, and a
drive 100 MHz away leaves it at 0.96.

| 2 percent spread, drive fixed | 2 percent spread, drive tracked |
|---|---|
| 4 of 100 chips reset | 100 of 100 chips reset |

The failure is calibration and not fabrication. A fixed frequency misses the
sideband of a qubit that moved by 100 MHz, and tracking the sideband to the
measured frequency recovers every chip.

## The second excited state, driven

The static search found no point that empties |1> and |2> together. The driven
graph does it with two tones. One tone is at the difference of the reset mode
and the |2> to |1> spacing, 820 MHz. It moves |2,0> to |1,1>. The other tone is
at 500 MHz and moves |1,0> to |0,1>. Each photon then leaves through the 5 MHz
line.

| tones | |2> left at 300 ns | |1> left at 300 ns |
|---|---|---|
| both, 20 MHz each | 0.0007 | 0.020 |
| only 500 MHz | 0.927 | 0.007 |
| only 820 MHz | 0.0005 | 0.960 |
| none | 0.951 | 0.048 |

Each tone does one stage and neither does the work of the other. The two tones
together empty |2> to 0.0007 and |1> to 0.020 in 300 ns. Most of that time is
the 200 ns photon lifetime, not the transfer.

The static wall was 2.1 us for one tone, and the shared zero made the two
targets fight. The driven path is not the same graph. The drive opens the
coupling only while it is on, and its frequency selects the level it moves.

| 2 percent spread, both tones tracked |
|---|
| 100 of 100 chips empty |2> below 0.05 in 300 ns |

The second tone is 320 MHz from the first, which is the anharmonicity. The two
sidebands stay apart under a 2 percent spread, so one tone does not eat the
other.

## The phase the |2> reset leaves on |0> and |1>

The 820 MHz tone is 320 MHz from the |1,0> to |0,1> line. So it pulls |1> as
well as moving |2>. That pull is a phase error on the pair the reset is meant
to leave alone.

The pull is measured two ways. The exact Floquet spectrum puts it at 236.6 kHz.
The master equation puts the phase at 0.4458 rad in 300 ns, which is 236.5 kHz.
The two methods do not share an approximation, and they agree to 0.1 kHz.

| estimate | pull on the pair |
|---|---|
| rotating wave, main sideband only | +312.5 kHz |
| exact Floquet, both sidebands | +236.6 kHz |

The counter rotating sideband takes 75.9 kHz, which is 24 percent of the
answer. A formula that drops it is wrong by a quarter, and the sign of the pull
comes from the drive sitting above the line. The |0,0> level does not move, so
the pull on |1,0> is the pull on the pair.

A second tone at 410 MHz is 90 MHz below the line. It pulls the pair the other
way. A scan of its amplitude finds the crossing at 8.798 MHz.

| tones | phase on the pair at 300 ns |
|---|---|
| none | 0.0000 rad |
| 820 MHz only | +0.4458 rad |
| 820 MHz and 410 MHz at 8.798 MHz | +0.0004 rad |

The pair keeps its coherence. The size of |rho01| is 0.971 against 0.988 with
no tone, and 0.982 with the reset tone alone. The reset is not damaged.

| tones | |2> left at 300 ns | |1> left at 300 ns |
|---|---|---|
| 820 MHz only | 0.0005 | 0.960 |
| 820 MHz and 410 MHz | 0.0005 | 0.940 |
| 820 MHz and 500 MHz | 0.0007 | 0.020 |

The 500 MHz tone empties |1> too. That is the full reset. The 410 MHz tone
leaves |1> at 0.940, so this pair of tones is a |2> reset and not a reset of
every level.

The zero is exact at one mode spacing and not on a wafer. A 410 MHz tone is
only 90 MHz from the line, so its own pull is large and its counter rotating
part moves when the spacing moves. The cancel does not follow the spacing.

| 2 percent on both frequencies, tones tracked | residual pull |
|---|---|
| median | -5.3 kHz |
| p5, p95 | -27.3, +16.1 kHz |
| worst of 40 chips | 51.6 kHz |
| chips that empty |2> in 300 ns | 40 of 40 |

So the phase error of the reset falls from 0.45 rad to 0.01 rad at the median
of a 2 percent wafer and 0.03 rad at the 95th percentile, and the |2> reset
still works on every chip. The residual is
not zero because the counter rotating term is tied to the mode spacing. A
Floquet check needs a common period and a drifted chip has none, so the wafer
run fits the phase at 100, 200 and 300 ns. Those times are whole periods of
both dressing wiggles, 320 MHz and 90 MHz, so the fast part of the phase
cancels and the fit reads the slow part.

## A zero ZZ point that survives a 2 percent wafer

Two transmons at 5.00 and 5.08 GHz with 320 MHz of anharmonicity. One coupler
at 6.2 GHz with 200 MHz, and 110 MHz to each qubit. A direct edge between the
qubits carries a sign.

The static ZZ comes from the exact spectrum of the 27 dimensional graph. The
four qubit states are matched to exact eigenstates by overlap, and the matching
must be a bijection or no number is reported. The exchange is the off diagonal
left after the coupler is eliminated.

| device | ZZ | exchange | swap |
|---|---|---|---|
| no direct edge | 1.01 MHz | 10.5 MHz | 24 ns |
| edge 6.9 MHz, coupler 6.2 GHz | 0 | 17.5 MHz | 14 ns |
| edge 5.4 MHz, coupler 6.8 GHz | -0.7 kHz | 12.3 MHz | 20 ns |

The sign that helps is the one that adds to the coupler path. An edge of the
opposite sign makes the ZZ larger at every value the scan tried, so the useful
zero lives on one side.

A zero at one coupler frequency is not a zero on a wafer. The question is how
fast the zero moves.

| 2 percent on both qubits and the coupler | ZZ median | ZZ p95 | swap p95 |
|---|---|---|---|
| no edge, 6.2 GHz | 1056 kHz | 1978 kHz | 26 ns |
| zero edge, 6.2 GHz | 12 kHz | 56 kHz | 15 ns |
| zero edge, 6.8 GHz | 3.2 kHz | 13.5 kHz | 21 ns |

The coupler at 6.8 GHz is the flat region. The ZZ moves 1 kHz for 20 MHz of
coupler shift there, against 4.5 kHz at 6.0 GHz. So this device holds |ZZ|
below 14 kHz at the 95th percentile of a 2 percent wafer, and it still swaps in
21 ns.

The result is not that the edge cancels the ZZ. It is that the edge moves the
zero to a coupler frequency where the zero is flat. A flat zero is what
survives a wafer.

Six of the seven gates pass. Gate6 fails because this graph has no readout
resonator, and gate6 reads mode 1 as the readout. That is a limit of the graph,
not a result about the coupler.

The elimination is not used for the ZZ. It agrees with the spectrum only to
176 kHz at the hard point, so the spectrum number stands alone. The exchange is
an off diagonal, not a simulated gate.

## What this is not

A certified model is not a chip. The ladder is not a flux basis, so high drive
ionization is outside the check. The filter is one linear mode with a Markov
bath, not a multi pole filter. The reset channel is driven for |1> and for
|2>, and both are in the ladder model. The ladder has one anharmonicity and no
higher nonlinearity, so a fluxonium or a SNAIL needs its own exact basis. The zero ZZ coupler is certified at 6 of 7 gates and it has no
readout mode. The nonlinear readout coupler was not attempted. The rotation
of the drive is not modelled, so the model says what the sideband does, not
how to shape the pulse. The two tone Floquet check needs a common period, so
the wafer run of the Stark cancel uses the master equation and a fit. The
cancel tone is found by a scan of its amplitude, and a shaped pulse or a
calibrated phase could do better than one detuned tone. The ratio windows in gate4 are declared thresholds, and the
disorder run shows they are the binding constraint, so their values matter more
than the notch.

## Commands

```bash
python -m qkern.run_suite
python -m qkern.benchmark
python -m qkern.graph_check
python -m qkern.notch
python -m qkern.charge
python -m qkern.reset
python -m qkern.driven
python -m qkern.zz
python -m qkern.q2d --check
python -m qkern.q2d --rounds=3
python -m qkern.q2d_try q2d_session.json
```

Python 3.11 or newer, with `numpy` and `z3-solver`.

## A model in six lines

```python
from qkern.gates import run_kernel
from qkern.ir import make_transmon

device = make_transmon(omega_q=2 * 3.141592653589793 * 5.0e9,
                       alpha=-2 * 3.141592653589793 * 0.33e9,
                       T_qubit=0.020, T_res=0.020, T1=20e-6)
report = run_kernel(device)
print(report.first_failure)
```

## Layout

`ir.py` holds the model, the baths and the regime. `dynamics.py` holds the
Hamiltonian, the jump operators, the Liouvillian, the steady state and an RK4
integrator. `gates.py` holds the seven gates. `suite.py` holds the 23 cases.
`benchmark.py` holds the anchored device. `run_suite.py` prints the table.
`q2d_briefs.py` holds the thirteen briefs. `q2d.py` holds the text-to-device
test and its two conditions. `q2d_try.py` runs one spec through the seven
gates, for the design half. `graph.py` holds the multi-mode model and the same
seven gates on it. `graph_check.py` proves the graph engine against the two
mode engine. `notch.py` runs the three mode readout search and the disorder
test. `charge.py` runs the charge basis cross-check. `reset.py` runs the |1>
protection and |2> drain search. `driven.py` holds the time dependent graph,
the rotating frame integrator, the Floquet check, the parametric reset, the
exact Floquet spectrum of a drive and the Stark cancel.
`zz.py` holds the two qubit coupler, the exact ZZ, the signed edge scan and the
2 percent wafer.

## Limits

The transmon is a weakly anharmonic ladder, not a charge basis cosine, so a
large EJ over EC ratio shows up only through alpha. Baths are Markov with a
diagonal Kossakowski matrix, so cross correlated or coloured noise is out of
reach. Gates 5 and 6 use declared thresholds, which are design choices and not
laws of nature. There is no pulse level control, no flux line, no calibration
data and no FEM or SPICE model behind the device.
