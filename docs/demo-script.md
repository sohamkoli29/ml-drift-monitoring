# 8-minute demo (browser only)

Everything happens at http://localhost:8080. Before the examiner arrives: start the stack,
open the app, press **Reset demo**, and set the speed to **Normal**. Keep this page on a
second screen or printed.

## 0:00 - 0:45 · The problem, on the Loop page

Point at the headline and the loop circuit.

> "A model trained on last year's data slowly gets worse when the world changes. This system
> watches every 1,000 predictions, measures whether the data changed in three different ways,
> and closes the loop: it retrains only when the evidence is strong, keeps the new model only
> if it is clearly better, and rolls back if it disappoints on live data. Everything you see is
> fetched live from the running services; there is no recorded video."

Point at the header: "Serving v1", and the three green heartbeat dots.

## 0:45 - 1:30 · Start the guided demo

Press **Run the guided demo**. The log empties and window 1 appears after a few seconds.

> "This replays production rows the model has never seen. For the first six windows nothing
> changes, so watch the strip stay green and F1 stay near 0.69."

Read the caption box aloud as it changes ("Normal traffic…").

## 1:30 - 2:30 · Drift arrives

Around window 7 the caption says *"Data changed here…"*, the strip turns red, and the
"Detectors agree" stage lights up.

> "From here people are younger and better educated, which the detectors can see, and who
> earns over 50K changes too, which they cannot see directly. All three methods agree in the
> very first drifted window, so the policy triggers."

Point at "Collect labelled data": the bar fills to 4,000.

> "It needs real labels before it can learn the new pattern. In the demo labels arrive at
> once; in real life this is the slowest step."

## 2:30 - 4:30 · How drift is measured

Click a red window in the strip (window 8 works well). The **How drift is measured** page
opens on that window. Pick **age**.

- **PSI:** "Grey bars are the training data, blue bars the live window. Each bin adds
  (q − p)·ln(q/p); bins whose share moved add most; the total lands in the red zone above 0.25."
- **KS:** "The two cumulative curves; D is the biggest vertical gap. The p-value is far below
  the α we calibrated on drift-free data, so KS flags it."
- **Wasserstein:** "Each blue block is 5% of the live rows sliding to where the reference has
  that 5%. The total distance, divided by the reference spread, is far above this feature's threshold."

Then pick **occupation (category)**:

> "Categorical features have only PSI, with an extra bin for values never seen in training.
> KS and Wasserstein need numbers."

Scroll to the heat grid: "Every feature, every method, every window, live."

## 4:30 - 5:45 · The decision

Back to **Loop**. By now the circuit shows "Champion vs challenger" with two F1 bars and the
+0.01 gate, then "Promoted v2", and the model lane turns colour.

> "The challenger trained on the post-drift rows and scored about 0.65 against 0.54 for the
> old model on rows it never saw, which clears the +0.01 gate. The API hot-swapped to v2
> without a restart, and the monitor now compares against the new data, so the alarms stop."

Wait for "Verify live":

> "Validation on about 800 rows is noisy, roughly ±0.03, more than the 0.01 margin. So after
> 1,000 fresh labels we compare v2 with what v1 would have scored on the same rows. If v2
> lost, it would roll back automatically."

## 5:45 - 6:30 · How the drift was fixed

Open **How drift is fixed**. It shows the attempt that just ran. Step through it:

- **What changed in reality:** "Grouped by education, the share of Bachelors graduates earning
  over 50K went from about 41% to 58%. The old model still believes the old rate."
- **What it trained on:** "Older rows keep what still holds; post-drift rows count five times
  as much; the newest 800 rows are held back to judge both models."
- **The test:** "Same held-back rows, two confusion matrices: fewer red squares for the new
  model, and its F1 clears the +0.01 gate."
- **Why the alarms stop:** "The same window measured against the old training data is far
  off; against the rows the new model learned from, it is quiet. The drift was not undone.
  The system adopted it."
- **Live check:** "On 1,000 fresh rows the new model beat what the old one would have scored."

## 6:30 - 7:00 · Why it decided that (optional, if time allows)

Open **Decisions**.

> "Each row is one window: the three votes, how many were needed, the streak and what the
> policy did. Here is the window that triggered retraining, and here are the windows that
> arrived while retraining was already under way."

Optionally show the auto-retrain switch and **Retrain now**.

## 7:00 - 7:40 · The evidence

Open **Results**. Read the first findings aloud:

> "Across 5 seeds the methods are equally fast on strong drift; on weak gradual drift KS reacts
> first. On weak concept drift PSI never fired, so the vote never fired. That is an honest
> limit of the rule we specified. Retraining lifted F1 from 0.60 to about 0.67 on strong concept
> drift, a partial recovery. When only the features changed, 34 of 37 challengers were
> rightly rejected."

## 7:40 - 8:00 · Close

Open **Models** for a moment: "the registry, with champion and previous". Then return to the
Loop page.

> "One URL, one command, and the whole loop is visible, measured and reversible."

## If something goes wrong during the demo

- Nothing moves after pressing the button: check the three dots in the header. A red dot
  means a service is down: `docker compose ps`, then `docker compose restart monitor retrain`.
- To start over: **Reset demo**, then run the demo again (it resets by itself as well).
- The fast speed (about 1 minute) is useful when time is short.
