# 2. A forecast day starts at local midnight

**Problem.** The main comparison is between models told only the clock hour and models also told about the sun and UTC.

**Choice.** Each window is 24 hours from local midnight.

**Rejected: a fixed UTC start, as many grid datasets have.** The position in the window would then tell a clock-only model
the UTC hour, and the two kinds of model would no longer differ.

**Cost.** Days have 23, 24 or 25 hours. The 25th hour isn't forecast, and the change day is left out of the comparison.
