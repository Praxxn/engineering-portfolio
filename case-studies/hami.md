# Hami — Native file management

[Back to portfolio](../README.md)

**Status:** In development.  
**Focus:** Performance, large datasets, file browsing and interface responsiveness.

## Product problem

Large file collections can make browsing and classification slow or confusing. Hami explores a native macOS file management experience with an emphasis on browsing and responsiveness.

## Development work

- File indexing and classification workflows.
- Iteration on scrolling, file-name presentation and video classification.
- Performance measurement and automated testing during development.

## Quality and engineering considerations

A prior local development snapshot reported 42 passing tests and approximately 4.99 seconds for processing the first 50,000 items, with a first batch at approximately 2.09 seconds. These are self-reported, environment-dependent results, not independently reproduced benchmarks. Interface responsiveness and classification issues remain areas of ongoing improvement.

The project illustrates why perceived speed, incremental results and predictable classification matter alongside raw throughput.
