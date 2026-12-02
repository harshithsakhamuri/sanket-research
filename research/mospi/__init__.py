"""Real-data studies on the MoSPI Flash Reports (Central Sector Infrastructure Projects of
Rs.150 crore and above).

* June 2024 (464th report): ``python -m research.mospi.run_all`` -> results/mospi, figures/mospi;
  check with ``python -m research.mospi.check``.
* October 2026 (PAIMANA, 492nd report), all ongoing projects and the not-yet-due subset, plus
  the June-vs-October comparison: ``python -m research.mospi.run_all --study all`` ->
  results/mospi/oct2026, results/mospi/oct2026_not_yet_due (figures alike); check with
  ``python -m research.mospi.check_oct2026``.

Separate from the synthetic land-acquisition study: reads only the PDFs in ``Data/mospi/``,
writes only under ``results/mospi/``, ``figures/mospi/`` and ``Data/mospi/``.
"""
