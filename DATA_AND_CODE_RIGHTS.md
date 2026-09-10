# Data and code rights

This draft deliberately separates inspectable analysis logic from source recordings and
historical model assets.

## RAVDESS

The study used RAVDESS recordings, but this repository does not redistribute the original
audio or video. The public release must retain the dataset attribution and link to the
official source record. Review the source record and the current rights guidance before
redistributing derived tables, activations, or any model artifact trained on the recordings.

Official references:

- https://zenodo.org/records/1188976
- https://doi.org/10.1371/journal.pone.0196391
- https://affectivedatascience.com/licensing.html

## Historical model

The historical checkpoint and vendored MME2E model source are not included. The public draft
contains only the project analysis core. Do not add the checkpoint or copied model source until
the original source, weights, and all third-party components have an explicit redistribution
decision.

## Derived artifacts

The result JSON and figures are derived outputs. Their release remains conditional on confirming
that the dataset terms and the model/data provenance permit redistribution of these outputs.
No original recording may be embedded in a figure, test fixture, or example.
