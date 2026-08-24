# Engineering notes

## Problem framing

The central engineering question is not just whether pupil diameter correlates with cognitive effort, but whether recent pupil dynamics contain enough information to forecast an overload onset early enough to act on it.

That turns the project into two coupled problems:

1. **Risk estimation** - rank upcoming overload windows using a learned model.
2. **Decision policy** - convert risk scores into sparse, useful alerts under a trigger budget.

Treating these separately matters: a model can have reasonable ranking performance while still producing a poor alert stream.

## Signal pipeline

The evaluated pipeline:

- masks blinks and samples with confidence below 0.6;
- interpolates missing segments;
- applies light Gaussian smoothing (~20 ms);
- z-score normalizes within subject;
- creates 5 s windows with a 1 s step;
- labels windows as positive when an overload onset is approaching;
- compares logistic regression on engineered features with a TCN on raw windows.

The logistic-regression features are window mean, standard deviation, linear slope, mean absolute first difference, and the 95th percentile.

## Event definition

A major source of instability was the definition of an "overload event." The final pipeline uses hysteresis on the normalized pupil signal: enter at the subject-specific 95th percentile and exit below the 90th percentile. Short episodes are removed, nearby episodes are merged, and an optional slope gate rejects flat high plateaus.

This was an important lesson from the project: target construction can dominate downstream model behavior in physiological time-series work.

## Validation strategy

Evaluation is leave-one-subject-out (LOSO). For each held-out subject, the remaining subjects are used for training, with a time-ordered validation tail reserved inside training subjects for threshold selection. This keeps the test subject unseen during model fitting and trigger calibration.

## Why AUC-PR

Positive early-warning windows are rare, so AUC-PR is more informative than accuracy. The project also reports alert-level metrics that are closer to deployment behavior: early event recall, median lead time, and triggers per minute.

## Main takeaway

The simpler model generalized better in the small-data regime. Mean AUC-PR was 0.297 for logistic regression, 0.180 for the TCN, and 0.099 for the reactive slope baseline. The result is a useful reminder that architecture complexity does not substitute for data volume, target quality, or decision-policy design.
