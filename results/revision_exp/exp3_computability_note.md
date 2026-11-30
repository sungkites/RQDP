# Table 3 computability

Original condition: size 8, unit costs, r=1, half-count threshold; all complete batches. Finite-state cap: 120000; hard limit: 60.0s; exact-state limit: 2000000.

Per-batch admissible-state counts (first ten in dry run):

('flights', 'all', 0, 1536)
('flights', 'all', 1, 480)
('flights', 'all', 2, 152)
('flights', 'all', 3, 1536)
('flights', 'all', 4, 160)
('flights', 'all', 5, 896)
('flights', 'all', 6, 512)
('flights', 'all', 7, 152)
('flights', 'all', 8, 152)
('flights', 'all', 9, 272)

A table cell is numeric only if every planned task completed. Otherwise `limit_exceeded (completed/total)` is shown; no subset mean is substituted.
