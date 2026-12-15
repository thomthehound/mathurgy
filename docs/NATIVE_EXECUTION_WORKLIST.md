# Native heterogeneous execution — worklist

Temporary execution worklist for PR4 and any subsequent native-execution tranche. Preserve explicit native contracts; split target enablement and cross-target scheduling into separate reviews if qualification scope warrants. Compiler development follows native execution qualification at the supported boundaries.

## Target and representation qualification

- [ ] Implement a useful native CPU execution slice, independent of the scalar reference oracle, covering a contraction and a composed numerical workload. Qualify precision, layout, threading/vectorization where justified, and complete execution.
- [ ] Extend AIE2P resident execution with a bounded composed contraction, explicit tile-local storage, coefficient reuse and DMA/compute scheduling. Characterize AIE2 separately; physical qualification requires the respective hardware. No assumption of persistence across submissions.
- [ ] Compare selected numerical representations (native, decomposition, compensated or exact accumulation as appropriate) for real or complex contraction and residual-controlled solve. Include conversion and reconstruction costs.
- [ ] Demonstrate at least one mathematical composition on both GPUs and CPU, and a shared mathematical operation on AIE where available. Establish explicit transfer, placement, visibility and completion boundaries; measure a useful cross-target partition against single-target execution if physical support permits.
- [ ] Qualify sustained delivery across supported execution resources, including host preparation, DMA, independent and dependent numerical work, bounded admission and completion. Measure complete useful throughput and exposed dependency or resource stalls under ordinary operating policies. Avoid host-mediated dependencies where native execution can preserve the contract; do not require artificial activity or vendor-specific power management.
- [ ] Record concrete target differences and measured selection inputs without introducing a universal runtime, scheduler, graph object or IR. Unavailable hardware remains unqualified; incomplete target-wide coverage is not a compiler prerequisite.
