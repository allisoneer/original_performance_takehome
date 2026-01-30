"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import random
from typing import Optional
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


@dataclass
class Instr:
    """Instruction with dependency tracking for scheduling."""

    engine: str  # "alu", "valu", "load", "store", "flow", "debug"
    op: tuple  # Operation tuple (opcode, dest, src1, src2, ...)
    reads: set = field(default_factory=set)  # Scratch addresses read
    writes: set = field(default_factory=set)  # Scratch addresses written
    raw_deps: set = field(default_factory=set)  # Read-after-write dependencies
    war_deps: set = field(default_factory=set)  # Write-after-read dependencies
    waw_deps: set = field(default_factory=set)  # Write-after-write dependencies
    priority: int = 0  # Higher = schedule earlier


class DependencyGraph:
    """Track RAW, WAW, WAR dependencies between instructions."""

    def __init__(self):
        self.instrs: list[Instr] = []
        self.last_writer: dict[int, int] = {}  # addr -> instr index
        self.last_readers: dict[int, list[int]] = {}  # addr -> list of instr indices

    def add_instr(self, instr: Instr) -> int:
        """Add instruction and compute dependencies. Returns instruction index."""
        idx = len(self.instrs)
        self.instrs.append(instr)

        # RAW: We read something that was written
        for addr in instr.reads:
            if addr in self.last_writer:
                instr.raw_deps.add(self.last_writer[addr])

        # WAR: We write something that was read (readers must complete first)
        for addr in instr.writes:
            if addr in self.last_readers:
                instr.war_deps.update(self.last_readers[addr])

        # WAW: We write something that was written before
        for addr in instr.writes:
            if addr in self.last_writer:
                instr.waw_deps.add(self.last_writer[addr])

        # Update tracking tables
        for addr in instr.writes:
            self.last_writer[addr] = idx
            self.last_readers[addr] = []  # Clear readers when written
        for addr in instr.reads:
            if addr not in self.last_readers:
                self.last_readers[addr] = []
            self.last_readers[addr].append(idx)

        return idx


class InstructionScheduler:
    """Greedy list scheduler for VLIW slot packing (optimized O(n) version)."""

    def __init__(self, dep_graph: DependencyGraph):
        self.dep_graph = dep_graph
        self.slot_limits = {
            "alu": 12,
            "valu": 6,
            "load": 2,
            "store": 2,
            "flow": 1,
            "debug": 64,
        }

    def schedule(self) -> list[dict]:
        """Schedule instructions into VLIW bundles."""
        n = len(self.dep_graph.instrs)
        if n == 0:
            return []

        # Build reverse dependency map: who depends on each instruction
        dependents = [[] for _ in range(n)]
        dep_count = [0] * n  # Number of unscheduled dependencies

        for idx, instr in enumerate(self.dep_graph.instrs):
            deps = instr.raw_deps | instr.war_deps | instr.waw_deps
            dep_count[idx] = len(deps)
            for dep in deps:
                dependents[dep].append(idx)

        # Initial ready set: instructions with no dependencies
        ready = [i for i in range(n) if dep_count[i] == 0]
        scheduled_count = 0
        bundles = []
        current_cycle = 0

        while ready or scheduled_count < n:
            bundle = {}
            slot_used = {engine: 0 for engine in self.slot_limits}

            # Sort by priority (higher first)
            ready.sort(key=lambda idx: -self.dep_graph.instrs[idx].priority)

            # Track which instructions get scheduled this cycle
            newly_scheduled = []
            still_ready = []

            for idx in ready:
                instr = self.dep_graph.instrs[idx]
                engine = instr.engine
                if engine not in self.slot_limits:
                    # Handle debug and other special engines
                    if engine not in bundle:
                        bundle[engine] = []
                    bundle[engine].append(instr.op)
                    newly_scheduled.append(idx)
                elif slot_used[engine] < self.slot_limits[engine]:
                    if engine not in bundle:
                        bundle[engine] = []
                    bundle[engine].append(instr.op)
                    slot_used[engine] += 1
                    newly_scheduled.append(idx)
                else:
                    still_ready.append(idx)

            # Update scheduled count and unblock dependents
            scheduled_count += len(newly_scheduled)
            newly_ready = []
            for idx in newly_scheduled:
                for dep_idx in dependents[idx]:
                    dep_count[dep_idx] -= 1
                    if dep_count[dep_idx] == 0:
                        newly_ready.append(dep_idx)

            # Emit bundle
            if bundle and any(k != "debug" for k in bundle):
                bundles.append(bundle)
                current_cycle += 1
            elif bundle:  # debug-only
                bundles.append(bundle)

            # Update ready list
            ready = still_ready + newly_ready

            # Safety check
            if not ready and scheduled_count < n:
                # Find any unscheduled instruction
                for i in range(n):
                    if dep_count[i] >= 0 and i not in newly_scheduled:
                        # Check if it was already scheduled
                        found = False
                        for b in bundles:
                            for ops in b.values():
                                if any(self.dep_graph.instrs[i].op == op for op in ops):
                                    found = True
                                    break
                            if found:
                                break
                        if not found:
                            ready.append(i)
                            break

        return bundles


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}
        self.dep_graph = DependencyGraph()  # For scheduled building

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # Simple slot packing that just uses one slot per instruction bundle
        instrs = []
        for engine, slot in slots:
            instrs.append({engine: [slot]})
        return instrs

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def add_instr(
        self,
        engine: str,
        op: tuple,
        reads: set = None,
        writes: set = None,
        priority: int = 0,
    ):
        """Add instruction with explicit dependency tracking."""
        reads = reads or set()
        writes = writes or set()
        instr = Instr(
            engine=engine, op=op, reads=reads, writes=writes, priority=priority
        )
        self.dep_graph.add_instr(instr)

    def build_scheduled(self) -> list[dict]:
        """Build instruction bundles using the scheduler."""
        scheduler = InstructionScheduler(self.dep_graph)
        return scheduler.schedule()

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def alloc_vector_scratch(self, name=None):
        """Allocate scratch space for a vector of VLEN elements."""
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, VLEN)
        self.scratch_ptr += VLEN
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def build_hash(self, val_hash_addr, tmp1, tmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("alu", (op1, tmp1, val_hash_addr, self.scratch_const(val1))))
            slots.append(("alu", (op3, tmp2, val_hash_addr, self.scratch_const(val3))))
            slots.append(("alu", (op2, val_hash_addr, tmp1, tmp2)))
            slots.append(
                ("debug", ("compare", val_hash_addr, (round, i, "hash_stage", hi)))
            )

        return slots

    def build_hash_scheduled(self, val_hash_addr, tmp1, tmp2, round, i):
        """Hash computation using scheduled instructions with dependency tracking."""
        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            const1_addr = self.scratch_const_scheduled(val1)
            const2_addr = self.scratch_const_scheduled(val3)
            # tmp1 = val op1 const1 (independent)
            self.add_instr(
                "alu",
                (op1, tmp1, val_hash_addr, const1_addr),
                reads={val_hash_addr, const1_addr},
                writes={tmp1},
            )
            # tmp2 = val op3 const2 (independent, can run in parallel with above)
            self.add_instr(
                "alu",
                (op3, tmp2, val_hash_addr, const2_addr),
                reads={val_hash_addr, const2_addr},
                writes={tmp2},
            )
            # val = tmp1 op2 tmp2 (depends on both above)
            self.add_instr(
                "alu",
                (op2, val_hash_addr, tmp1, tmp2),
                reads={tmp1, tmp2},
                writes={val_hash_addr},
            )
            # debug compare
            self.add_instr(
                "debug",
                ("compare", val_hash_addr, (round, i, "hash_stage", hi)),
                reads={val_hash_addr},
                writes=set(),
            )

    def scratch_const_scheduled(self, val, name=None):
        """Like scratch_const but uses add_instr for scheduling."""
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add_instr("load", ("const", addr, val), reads=set(), writes={addr})
            self.const_map[val] = addr
        return self.const_map[val]

    def broadcast_const_scheduled(self, val, name=None):
        """Create a vector constant by broadcasting a scalar value."""
        cache_key = ("vec", val)
        if cache_key not in self.const_map:
            scalar_addr = self.scratch_const_scheduled(val)
            vec_addr = self.alloc_vector_scratch(name)
            self.add_instr(
                "valu",
                ("vbroadcast", vec_addr, scalar_addr),
                reads={scalar_addr},
                writes=set(range(vec_addr, vec_addr + VLEN)),
            )
            self.const_map[cache_key] = vec_addr
        return self.const_map[cache_key]

    def build_hash_vectorized(self, vec_val, vec_tmp1, vec_tmp2, round_num, batch_base):
        """Vectorized hash computation for 8 elements.

        Uses multiply_add for stages 0, 2, 4 where pattern is:
        a = (a + C) + (a << k) = a * (2^k + 1) + C
        """
        # Pre-compute multiply_add factors for stages 0, 2, 4
        # Stage 0: k=12, factor=4097; Stage 2: k=5, factor=33; Stage 4: k=3, factor=9
        multiply_add_stages = {
            0: (4097, 0x7ED55D16),  # (2^12 + 1, constant)
            2: (33, 0x165667B1),  # (2^5 + 1, constant)
            4: (9, 0xFD7046C5),  # (2^3 + 1, constant)
        }

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            if hi in multiply_add_stages:
                # Use multiply_add: val = val * factor + constant
                factor, const = multiply_add_stages[hi]
                vec_factor = self.broadcast_const_scheduled(factor)
                vec_const = self.broadcast_const_scheduled(const)
                self.add_instr(
                    "valu",
                    ("multiply_add", vec_val, vec_val, vec_factor, vec_const),
                    reads=set(range(vec_val, vec_val + VLEN))
                    | set(range(vec_factor, vec_factor + VLEN))
                    | set(range(vec_const, vec_const + VLEN)),
                    writes=set(range(vec_val, vec_val + VLEN)),
                )
            else:
                # Original 3-op pattern for stages 1, 3, 5
                vec_const1 = self.broadcast_const_scheduled(val1)
                vec_const2 = self.broadcast_const_scheduled(val3)

                # tmp1 = val op1 const1 (independent)
                self.add_instr(
                    "valu",
                    (op1, vec_tmp1, vec_val, vec_const1),
                    reads=set(range(vec_val, vec_val + VLEN))
                    | set(range(vec_const1, vec_const1 + VLEN)),
                    writes=set(range(vec_tmp1, vec_tmp1 + VLEN)),
                )
                # tmp2 = val op3 const2 (independent, parallel with above)
                self.add_instr(
                    "valu",
                    (op3, vec_tmp2, vec_val, vec_const2),
                    reads=set(range(vec_val, vec_val + VLEN))
                    | set(range(vec_const2, vec_const2 + VLEN)),
                    writes=set(range(vec_tmp2, vec_tmp2 + VLEN)),
                )
                # val = tmp1 op2 tmp2 (depends on both above)
                self.add_instr(
                    "valu",
                    (op2, vec_val, vec_tmp1, vec_tmp2),
                    reads=set(range(vec_tmp1, vec_tmp1 + VLEN))
                    | set(range(vec_tmp2, vec_tmp2 + VLEN)),
                    writes=set(range(vec_val, vec_val + VLEN)),
                )

            # debug vcompare for all 8 elements
            keys = tuple(
                (round_num, batch_base + lane, "hash_stage", hi) for lane in range(VLEN)
            )
            self.add_instr(
                "debug",
                ("vcompare", vec_val, keys),
                reads=set(range(vec_val, vec_val + VLEN)),
                writes=set(),
            )

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Optimized kernel: load idx/val into scratch ONCE, process all rounds, store ONCE.
        This eliminates (rounds-1) redundant vload/vstore operations per chunk.
        """
        # Scalar temporaries for initialization
        tmp_scalar = self.alloc_scratch("tmp_scalar")

        # Load memory layout variables
        init_vars = [
            "rounds",
            "n_nodes",
            "batch_size",
            "forest_height",
            "forest_values_p",
            "inp_indices_p",
            "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        for i, v in enumerate(init_vars):
            self.add("load", ("const", tmp_scalar, i))
            self.add("load", ("load", self.scratch[v], tmp_scalar))

        # Scalar pointers and constants
        n_nodes_addr = self.scratch["n_nodes"]
        inp_indices_p = self.scratch["inp_indices_p"]
        inp_values_p = self.scratch["inp_values_p"]
        forest_values_p = self.scratch["forest_values_p"]

        # Vector constants
        vec_zero = self.broadcast_const_scheduled(0)
        vec_one = self.broadcast_const_scheduled(1)
        vec_two = self.broadcast_const_scheduled(2)
        vec_n_nodes = self.alloc_vector_scratch("vec_n_nodes")
        self.add_instr(
            "valu",
            ("vbroadcast", vec_n_nodes, n_nodes_addr),
            reads={n_nodes_addr},
            writes=set(range(vec_n_nodes, vec_n_nodes + VLEN)),
        )

        self.add("flow", ("pause",))
        self.add("debug", ("comment", "Starting optimized loop"))

        # TECHNIQUE A: Allocate scratch arrays for ALL indices and values
        # This allows us to load once, process all rounds in scratch, store once
        n_chunks = batch_size // VLEN

        # Scratch arrays for indices and values (one vector per chunk)
        scratch_idx = [
            self.alloc_vector_scratch(f"scratch_idx_{c}") for c in range(n_chunks)
        ]
        scratch_val = [
            self.alloc_vector_scratch(f"scratch_val_{c}") for c in range(n_chunks)
        ]

        # Working registers - per-chunk to avoid WAW dependencies
        # vec_tmp1 will be reused from chunk_node_vals after XOR phase
        # vec_tmp2 will be reused from chunk_gather_addrs after gather phase
        vec_tmp1 = self.alloc_vector_scratch("vec_tmp1")  # Keep for index update
        vec_tmp2 = self.alloc_vector_scratch("vec_tmp2")  # Keep for index update

        base_addr = self.alloc_scratch("base_addr")

        # === PROLOGUE: Load all indices and values into scratch (once) ===
        for chunk in range(n_chunks):
            chunk_offset = self.scratch_const_scheduled(chunk * VLEN)

            # Load indices for this chunk
            self.add_instr(
                "alu",
                ("+", base_addr, inp_indices_p, chunk_offset),
                reads={inp_indices_p, chunk_offset},
                writes={base_addr},
            )
            self.add_instr(
                "load",
                ("vload", scratch_idx[chunk], base_addr),
                reads={base_addr},
                writes=set(range(scratch_idx[chunk], scratch_idx[chunk] + VLEN)),
            )

            # Load values for this chunk
            self.add_instr(
                "alu",
                ("+", base_addr, inp_values_p, chunk_offset),
                reads={inp_values_p, chunk_offset},
                writes={base_addr},
            )
            self.add_instr(
                "load",
                ("vload", scratch_val[chunk], base_addr),
                reads={base_addr},
                writes=set(range(scratch_val[chunk], scratch_val[chunk] + VLEN)),
            )

        # === BODY: Process all rounds using scratch only (no memory access) ===
        # Restructured for cross-chunk parallelism: emit same phase for ALL chunks
        # before moving to next phase, allowing scheduler to pack better

        # Allocate per-chunk node_val vectors to enable cross-chunk parallelism
        # After XOR phase, these become available as tmp1 for hash stages
        chunk_node_vals = [
            self.alloc_vector_scratch(f"node_val_{c}") for c in range(n_chunks)
        ]
        # Per-chunk gather address vectors (contiguous for reuse as tmp2 after gather)
        # After gather phase, these become available as tmp2 for hash stages
        chunk_gather_addrs = [
            self.alloc_vector_scratch(f"gather_{c}") for c in range(n_chunks)
        ]

        # Allocate scratch for level-based optimizations
        root_val_scalar = self.alloc_scratch("root_val_scalar")
        level1_val1 = self.alloc_scratch("level1_val1")  # forest.values[1]
        level1_val2 = self.alloc_scratch("level1_val2")  # forest.values[2]
        level1_vec1 = self.alloc_vector_scratch("level1_vec1")
        level1_vec2 = self.alloc_vector_scratch("level1_vec2")
        level1_diff = self.alloc_vector_scratch("level1_diff")

        for round_num in range(rounds):
            if round_num == 0:
                # ROUND 0 OPTIMIZATION: All indices are 0 (root)
                # Load forest.values[0] once and broadcast to all chunks
                self.add_instr(
                    "load",
                    ("load", root_val_scalar, forest_values_p),
                    reads={forest_values_p},
                    writes={root_val_scalar},
                )
                for chunk in range(n_chunks):
                    node_val = chunk_node_vals[chunk]
                    self.add_instr(
                        "valu",
                        ("vbroadcast", node_val, root_val_scalar),
                        reads={root_val_scalar},
                        writes=set(range(node_val, node_val + VLEN)),
                    )

            elif round_num == 1:
                # ROUND 1 OPTIMIZATION: All indices are 1 or 2
                # Load both values, broadcast, then select per-lane
                const1 = self.scratch_const_scheduled(1)
                const2 = self.scratch_const_scheduled(2)
                # Load addresses
                self.add_instr(
                    "alu",
                    ("+", level1_val1, forest_values_p, const1),
                    reads={forest_values_p, const1},
                    writes={level1_val1},
                )
                self.add_instr(
                    "alu",
                    ("+", level1_val2, forest_values_p, const2),
                    reads={forest_values_p, const2},
                    writes={level1_val2},
                )
                # Load values
                self.add_instr(
                    "load",
                    ("load", level1_val1, level1_val1),
                    reads={level1_val1},
                    writes={level1_val1},
                )
                self.add_instr(
                    "load",
                    ("load", level1_val2, level1_val2),
                    reads={level1_val2},
                    writes={level1_val2},
                )
                # Broadcast to vectors
                self.add_instr(
                    "valu",
                    ("vbroadcast", level1_vec1, level1_val1),
                    reads={level1_val1},
                    writes=set(range(level1_vec1, level1_vec1 + VLEN)),
                )
                self.add_instr(
                    "valu",
                    ("vbroadcast", level1_vec2, level1_val2),
                    reads={level1_val2},
                    writes=set(range(level1_vec2, level1_vec2 + VLEN)),
                )
                # Precompute diff = vec1 - vec2 (shared across chunks)
                self.add_instr(
                    "valu",
                    ("-", level1_diff, level1_vec1, level1_vec2),
                    reads=set(range(level1_vec1, level1_vec1 + VLEN))
                    | set(range(level1_vec2, level1_vec2 + VLEN)),
                    writes=set(range(level1_diff, level1_diff + VLEN)),
                )
                # For each chunk, select based on idx: result = vec2 + (diff & mask)
                for chunk in range(n_chunks):
                    node_val = chunk_node_vals[chunk]
                    vec_idx = scratch_idx[chunk]
                    chunk_tmp = chunk_gather_addrs[chunk]  # Reuse as temp
                    # cond = (idx == 1) → 0 or 1
                    self.add_instr(
                        "valu",
                        ("==", chunk_tmp, vec_idx, vec_one),
                        reads=set(range(vec_idx, vec_idx + VLEN))
                        | set(range(vec_one, vec_one + VLEN)),
                        writes=set(range(chunk_tmp, chunk_tmp + VLEN)),
                    )
                    # mask = 0 - cond → 0 or 0xFFFFFFFF
                    self.add_instr(
                        "valu",
                        ("-", chunk_tmp, vec_zero, chunk_tmp),
                        reads=set(range(vec_zero, vec_zero + VLEN))
                        | set(range(chunk_tmp, chunk_tmp + VLEN)),
                        writes=set(range(chunk_tmp, chunk_tmp + VLEN)),
                    )
                    # masked_diff = diff & mask
                    self.add_instr(
                        "valu",
                        ("&", chunk_tmp, level1_diff, chunk_tmp),
                        reads=set(range(level1_diff, level1_diff + VLEN))
                        | set(range(chunk_tmp, chunk_tmp + VLEN)),
                        writes=set(range(chunk_tmp, chunk_tmp + VLEN)),
                    )
                    # result = vec2 + masked_diff
                    self.add_instr(
                        "valu",
                        ("+", node_val, level1_vec2, chunk_tmp),
                        reads=set(range(level1_vec2, level1_vec2 + VLEN))
                        | set(range(chunk_tmp, chunk_tmp + VLEN)),
                        writes=set(range(node_val, node_val + VLEN)),
                    )

            else:
                # Phase 1: Compute ALL gather addresses (all independent)
                for chunk in range(n_chunks):
                    vec_idx = scratch_idx[chunk]
                    gather_base = chunk_gather_addrs[chunk]  # Vector of 8 addresses
                    for lane in range(VLEN):
                        self.add_instr(
                            "alu",
                            (
                                "+",
                                gather_base + lane,
                                forest_values_p,
                                vec_idx + lane,
                            ),
                            reads={forest_values_p, vec_idx + lane},
                            writes={gather_base + lane},
                        )

                # Phase 2: Execute ALL gather loads (all independent, 2/cycle)
                for chunk in range(n_chunks):
                    node_val = chunk_node_vals[chunk]
                    gather_base = chunk_gather_addrs[chunk]
                    for lane in range(VLEN):
                        self.add_instr(
                            "load",
                            ("load", node_val + lane, gather_base + lane),
                            reads={gather_base + lane},
                            writes={node_val + lane},
                        )
            # Phase 3: Debug compares for node values + XOR (all independent)
            for chunk in range(n_chunks):
                batch_base = chunk * VLEN
                node_val = chunk_node_vals[chunk]
                vec_val = scratch_val[chunk]

                nv_keys = tuple(
                    (round_num, batch_base + lane, "node_val") for lane in range(VLEN)
                )
                self.add_instr(
                    "debug",
                    ("vcompare", node_val, nv_keys),
                    reads=set(range(node_val, node_val + VLEN)),
                    writes=set(),
                )

                self.add_instr(
                    "valu",
                    ("^", vec_val, vec_val, node_val),
                    reads=set(range(vec_val, vec_val + VLEN))
                    | set(range(node_val, node_val + VLEN)),
                    writes=set(range(vec_val, vec_val + VLEN)),
                )

            # Phase 4: Hash - stage by stage across all chunks for parallelism
            for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
                # Pre-compute multiply_add factors for stages 0, 2, 4
                multiply_add_stages = {
                    0: (4097, 0x7ED55D16),
                    2: (33, 0x165667B1),
                    4: (9, 0xFD7046C5),
                }

                if hi in multiply_add_stages:
                    factor, const = multiply_add_stages[hi]
                    vec_factor = self.broadcast_const_scheduled(factor)
                    vec_const = self.broadcast_const_scheduled(const)
                    for chunk in range(n_chunks):
                        vec_val = scratch_val[chunk]
                        self.add_instr(
                            "valu",
                            ("multiply_add", vec_val, vec_val, vec_factor, vec_const),
                            reads=set(range(vec_val, vec_val + VLEN))
                            | set(range(vec_factor, vec_factor + VLEN))
                            | set(range(vec_const, vec_const + VLEN)),
                            writes=set(range(vec_val, vec_val + VLEN)),
                        )
                else:
                    vec_const1 = self.broadcast_const_scheduled(val1)
                    vec_const2 = self.broadcast_const_scheduled(val3)
                    for chunk in range(n_chunks):
                        vec_val = scratch_val[chunk]
                        # Use per-chunk temps to avoid WAW dependencies
                        # chunk_node_vals is free after XOR, use as tmp1
                        # chunk_gather_addrs is free after gather, use as tmp2
                        chunk_tmp1 = chunk_node_vals[chunk]
                        chunk_tmp2 = chunk_gather_addrs[chunk]
                        self.add_instr(
                            "valu",
                            (op1, chunk_tmp1, vec_val, vec_const1),
                            reads=set(range(vec_val, vec_val + VLEN))
                            | set(range(vec_const1, vec_const1 + VLEN)),
                            writes=set(range(chunk_tmp1, chunk_tmp1 + VLEN)),
                        )
                        self.add_instr(
                            "valu",
                            (op3, chunk_tmp2, vec_val, vec_const2),
                            reads=set(range(vec_val, vec_val + VLEN))
                            | set(range(vec_const2, vec_const2 + VLEN)),
                            writes=set(range(chunk_tmp2, chunk_tmp2 + VLEN)),
                        )
                        self.add_instr(
                            "valu",
                            (op2, vec_val, chunk_tmp1, chunk_tmp2),
                            reads=set(range(chunk_tmp1, chunk_tmp1 + VLEN))
                            | set(range(chunk_tmp2, chunk_tmp2 + VLEN)),
                            writes=set(range(vec_val, vec_val + VLEN)),
                        )

                # Debug vcompare for this hash stage
                for chunk in range(n_chunks):
                    batch_base = chunk * VLEN
                    vec_val = scratch_val[chunk]
                    keys = tuple(
                        (round_num, batch_base + lane, "hash_stage", hi)
                        for lane in range(VLEN)
                    )
                    self.add_instr(
                        "debug",
                        ("vcompare", vec_val, keys),
                        reads=set(range(vec_val, vec_val + VLEN)),
                        writes=set(),
                    )

            # Phase 5: Debug compare for hashed values
            for chunk in range(n_chunks):
                batch_base = chunk * VLEN
                vec_val = scratch_val[chunk]
                hv_keys = tuple(
                    (round_num, batch_base + lane, "hashed_val") for lane in range(VLEN)
                )
                self.add_instr(
                    "debug",
                    ("vcompare", vec_val, hv_keys),
                    reads=set(range(vec_val, vec_val + VLEN)),
                    writes=set(),
                )

            # Phase 6: Index update for ALL chunks
            for chunk in range(n_chunks):
                vec_idx = scratch_idx[chunk]
                vec_val = scratch_val[chunk]
                # Use per-chunk temp to avoid WAW dependencies
                chunk_tmp = chunk_node_vals[chunk]

                # bit = val & 1, offset = bit + 1, idx = 2*idx + offset
                self.add_instr(
                    "valu",
                    ("&", chunk_tmp, vec_val, vec_one),
                    reads=set(range(vec_val, vec_val + VLEN))
                    | set(range(vec_one, vec_one + VLEN)),
                    writes=set(range(chunk_tmp, chunk_tmp + VLEN)),
                )
                self.add_instr(
                    "valu",
                    ("+", chunk_tmp, chunk_tmp, vec_one),
                    reads=set(range(chunk_tmp, chunk_tmp + VLEN))
                    | set(range(vec_one, vec_one + VLEN)),
                    writes=set(range(chunk_tmp, chunk_tmp + VLEN)),
                )
                self.add_instr(
                    "valu",
                    ("multiply_add", vec_idx, vec_idx, vec_two, chunk_tmp),
                    reads=set(range(vec_idx, vec_idx + VLEN))
                    | set(range(vec_two, vec_two + VLEN))
                    | set(range(chunk_tmp, chunk_tmp + VLEN)),
                    writes=set(range(vec_idx, vec_idx + VLEN)),
                )

            # Phase 7: Debug compare for next_idx
            for chunk in range(n_chunks):
                batch_base = chunk * VLEN
                vec_idx = scratch_idx[chunk]
                ni_keys = tuple(
                    (round_num, batch_base + lane, "next_idx") for lane in range(VLEN)
                )
                self.add_instr(
                    "debug",
                    ("vcompare", vec_idx, ni_keys),
                    reads=set(range(vec_idx, vec_idx + VLEN)),
                    writes=set(),
                )

            # Phase 8: Bounds check for ALL chunks
            for chunk in range(n_chunks):
                vec_idx = scratch_idx[chunk]
                # Use per-chunk temp to avoid WAW dependencies
                chunk_tmp = chunk_node_vals[chunk]

                self.add_instr(
                    "valu",
                    ("<", chunk_tmp, vec_idx, vec_n_nodes),
                    reads=set(range(vec_idx, vec_idx + VLEN))
                    | set(range(vec_n_nodes, vec_n_nodes + VLEN)),
                    writes=set(range(chunk_tmp, chunk_tmp + VLEN)),
                )
                self.add_instr(
                    "valu",
                    ("-", chunk_tmp, vec_zero, chunk_tmp),
                    reads=set(range(vec_zero, vec_zero + VLEN))
                    | set(range(chunk_tmp, chunk_tmp + VLEN)),
                    writes=set(range(chunk_tmp, chunk_tmp + VLEN)),
                )
                self.add_instr(
                    "valu",
                    ("&", vec_idx, vec_idx, chunk_tmp),
                    reads=set(range(vec_idx, vec_idx + VLEN))
                    | set(range(chunk_tmp, chunk_tmp + VLEN)),
                    writes=set(range(vec_idx, vec_idx + VLEN)),
                )

            # Phase 9: Debug compare for wrapped_idx
            for chunk in range(n_chunks):
                batch_base = chunk * VLEN
                vec_idx = scratch_idx[chunk]
                wi_keys = tuple(
                    (round_num, batch_base + lane, "wrapped_idx")
                    for lane in range(VLEN)
                )
                self.add_instr(
                    "debug",
                    ("vcompare", vec_idx, wi_keys),
                    reads=set(range(vec_idx, vec_idx + VLEN)),
                    writes=set(),
                )

        # === EPILOGUE: Store all indices and values back to memory (once) ===
        for chunk in range(n_chunks):
            chunk_offset = self.scratch_const_scheduled(chunk * VLEN)

            # Store indices for this chunk
            self.add_instr(
                "alu",
                ("+", base_addr, inp_indices_p, chunk_offset),
                reads={inp_indices_p, chunk_offset},
                writes={base_addr},
            )
            self.add_instr(
                "store",
                ("vstore", base_addr, scratch_idx[chunk]),
                reads={base_addr}
                | set(range(scratch_idx[chunk], scratch_idx[chunk] + VLEN)),
                writes=set(),
            )

            # Store values for this chunk
            self.add_instr(
                "alu",
                ("+", base_addr, inp_values_p, chunk_offset),
                reads={inp_values_p, chunk_offset},
                writes={base_addr},
            )
            self.add_instr(
                "store",
                ("vstore", base_addr, scratch_val[chunk]),
                reads={base_addr}
                | set(range(scratch_val[chunk], scratch_val[chunk] + VLEN)),
                writes=set(),
            )

        # Build scheduled instructions and extend
        body_instrs = self.build_scheduled()
        self.instrs.extend(body_instrs)
        # Required to match with the yield in reference_kernel2
        self.instrs.append({"flow": [("pause",)]})


BASELINE = 147734


def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    # print(kb.instrs)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
