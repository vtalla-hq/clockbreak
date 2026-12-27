# 1. All demand goes through one class

**Problem.** A forecast that sees even one unpublished hour looks better than it is, and nobody notices.

**Choice.** `WindowSet` is the only way to get demand. It cuts history at the last hour already published for that region and
hides the targets while predicting. A second check wrecks unpublished values and fails the run if a forecast moves.

**Rejected: let each model build its own inputs.** Four kinds of model would mean four chances to get the delay wrong.

**Cost.** Odd inputs need a change to the shared class. The check samples three windows per region, so it isn't a full proof.
