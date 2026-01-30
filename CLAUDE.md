# Performance Take-Home: VLIW/SIMD Kernel Optimization

## Critical Rules
- **NEVER MODIFY the `tests/` directory** - Tests are frozen to ensure valid solutions
- Always verify with `just test` before claiming cycle improvements
- Always run `git diff origin/main tests/` to confirm tests unchanged

## Goal
Optimize `KernelBuilder.build_kernel()` in `perf_takehome.py` to achieve **under 1,200 cycles**.
- Current baseline: 147,734 cycles
- Best known: 1,363 cycles (Claude Opus 4.5 improved harness)
- Test params: forest_height=10, rounds=16, batch_size=256

## Architecture Quick Reference

### Slot Limits (per cycle)
| Engine | Slots | Description |
|--------|-------|-------------|
| alu    | 12    | Scalar ALU operations |
| valu   | 6     | Vector ALU (8-wide SIMD) |
| load   | 2     | Memory loads |
| store  | 2     | Memory stores |
| flow   | 1     | Control flow |

### Key Constants
- `VLEN = 8` — Vector width
- `N_CORES = 1` — Single core only
- `SCRATCH_SIZE = 1536` — Available scratch space

### Vector Operations (problem.py:254-298)
- `vbroadcast(dest, src)` — Scalar to 8-element vector
- `valu(op, dest, a1, a2)` — Vector ALU: +, -, *, ^, &, |, <<, >>, %, <, ==
- `multiply_add(dest, a, b, c)` — Fused multiply-add
- `vload(dest, addr)` — Load 8 contiguous elements
- `vstore(addr, src)` — Store 8 elements
- `vselect(dest, cond, a, b)` — Vector conditional select

## Key Files
- `perf_takehome.py:88-175` — `build_kernel()` - MAIN OPTIMIZATION TARGET
- `perf_takehome.py:51-56` — `build()` - Slot packing (currently trivial)
- `perf_takehome.py:77-86` — `build_hash()` - Hash stage generation
- `problem.py:48-55` — SLOT_LIMITS
- `problem.py:254-298` — Vector ISA implementation
- `problem.py:467-484` — Reference kernel algorithm

## Current Bottlenecks (in order of impact)
1. **Trivial slot packing** (`perf_takehome.py:51-56`): 1 instruction per cycle, wastes 90%+ parallelism
2. **No vectorization**: VALU completely unused, batch elements processed serially
3. **Hash serialization** (`perf_takehome.py:77-86`): 24 instructions when 12 cycles optimal
4. **Memory gather**: Tree lookups by computed index cannot be vectorized (fundamental limit)

## Optimization Strategies (ranked by impact)
1. **SIMD Vectorization**: Process 8 batch elements per iteration → ~10-13× speedup
2. **VLIW Slot Packing**: Pack independent ops into same cycle → ~2-3× speedup
3. **Hash Parallelization**: Parallelize within-stage operations → ~2× on hash
4. **Software Pipelining**: Overlap loads with computation → ~1.2-1.5× speedup

## Memory Layout
```
mem[0] = rounds           mem[4] = forest_values_p
mem[1] = n_nodes          mem[5] = inp_indices_p (CONTIGUOUS)
mem[2] = batch_size       mem[6] = inp_values_p (CONTIGUOUS)
mem[3] = forest_height    mem[7] = extra_room
```

## Workflow Commands
```bash
just test      # Run correctness + cycle count (primary verification)
just cycles    # Quick cycle count only
just trace     # Generate Perfetto trace for visualization
just watch     # Start trace visualization server
just verify    # Confirm tests/ unchanged from origin
```

## Debugging Tips
- Use `just trace` then `just watch` to visualize instruction scheduling in Perfetto
- Add `debug` engine instructions for comparing against reference values
- The `pause` instruction syncs with `yield` in reference_kernel2 for step debugging
- Check scratch_map in traces to see named variable values

## Key Insight
Batch elements within a round are **completely independent** — perfect for vectorization.
Rounds have loop-carried dependencies via memory writes — cannot pipeline across rounds.
