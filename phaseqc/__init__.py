"""phaseqc: quality control for phase-contrast images of adherent cell cultures.

The package answers three routine questions about a culture from label-free
phase-contrast images, and measures how much artifact clean-up helps answer
them:

* Is this image usable? (focus, illumination, debris)
* How much of the surface is covered (confluence), and how many cells are there?
* Does removing the phase-contrast halo and uneven illumination make standard,
  unretrained segmenters more accurate, especially on microscopes they were not
  tuned on?
"""

__version__ = "0.1.0"
