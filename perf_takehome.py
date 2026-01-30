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
        """Vectorized hash computation for 8 elements."""
        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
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
        Vectorized kernel processing 8 batch elements per iteration.
        Uses SIMD operations for maximum parallelism.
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
        self.add("debug", ("comment", "Starting vectorized loop"))

        # Vector scratch registers
        vec_idx = self.alloc_vector_scratch("vec_idx")
        vec_val = self.alloc_vector_scratch("vec_val")
        vec_node_val = self.alloc_vector_scratch("vec_node_val")
        vec_tmp1 = self.alloc_vector_scratch("vec_tmp1")
        vec_tmp2 = self.alloc_vector_scratch("vec_tmp2")
        vec_tmp3 = self.alloc_vector_scratch("vec_tmp3")

        # Scalar temporaries for gather (8 address computations)
        gather_addrs = [
            self.alloc_scratch(f"gather_addr_{lane}") for lane in range(VLEN)
        ]

        # Separate base addresses to avoid WAW dependencies
        idx_base_addr = self.alloc_scratch("idx_base_addr")
        val_base_addr = self.alloc_scratch("val_base_addr")

        for round_num in range(rounds):
            # Process batch in chunks of VLEN (8)
            for batch_base in range(0, batch_size, VLEN):
                # Calculate base addresses for this chunk (compute both in parallel)
                chunk_offset = self.scratch_const_scheduled(batch_base)

                # idx_base = inp_indices_p + batch_base
                self.add_instr(
                    "alu",
                    ("+", idx_base_addr, inp_indices_p, chunk_offset),
                    reads={inp_indices_p, chunk_offset},
                    writes={idx_base_addr},
                )

                # val_base = inp_values_p + batch_base (parallel with idx_base)
                self.add_instr(
                    "alu",
                    ("+", val_base_addr, inp_values_p, chunk_offset),
                    reads={inp_values_p, chunk_offset},
                    writes={val_base_addr},
                )

                # Vector load indices (contiguous)
                self.add_instr(
                    "load",
                    ("vload", vec_idx, idx_base_addr),
                    reads={idx_base_addr},
                    writes=set(range(vec_idx, vec_idx + VLEN)),
                )

                # Vector load values (contiguous, parallel with indices)
                self.add_instr(
                    "load",
                    ("vload", vec_val, val_base_addr),
                    reads={val_base_addr},
                    writes=set(range(vec_val, vec_val + VLEN)),
                )

                # Debug compare for indices
                idx_keys = tuple(
                    (round_num, batch_base + lane, "idx") for lane in range(VLEN)
                )
                self.add_instr(
                    "debug",
                    ("vcompare", vec_idx, idx_keys),
                    reads=set(range(vec_idx, vec_idx + VLEN)),
                    writes=set(),
                )

                # Debug compare for values
                val_keys = tuple(
                    (round_num, batch_base + lane, "val") for lane in range(VLEN)
                )
                self.add_instr(
                    "debug",
                    ("vcompare", vec_val, val_keys),
                    reads=set(range(vec_val, vec_val + VLEN)),
                    writes=set(),
                )

                # GATHER: Load tree values (non-contiguous, requires 8 scalar loads)
                # Step 1: Compute all 8 addresses
                for lane in range(VLEN):
                    self.add_instr(
                        "alu",
                        ("+", gather_addrs[lane], forest_values_p, vec_idx + lane),
                        reads={forest_values_p, vec_idx + lane},
                        writes={gather_addrs[lane]},
                    )

                # Step 2: Load all 8 tree values
                for lane in range(VLEN):
                    self.add_instr(
                        "load",
                        ("load", vec_node_val + lane, gather_addrs[lane]),
                        reads={gather_addrs[lane]},
                        writes={vec_node_val + lane},
                    )

                # Debug compare for node values
                nv_keys = tuple(
                    (round_num, batch_base + lane, "node_val") for lane in range(VLEN)
                )
                self.add_instr(
                    "debug",
                    ("vcompare", vec_node_val, nv_keys),
                    reads=set(range(vec_node_val, vec_node_val + VLEN)),
                    writes=set(),
                )

                # vec_val = vec_val ^ vec_node_val
                self.add_instr(
                    "valu",
                    ("^", vec_val, vec_val, vec_node_val),
                    reads=set(range(vec_val, vec_val + VLEN))
                    | set(range(vec_node_val, vec_node_val + VLEN)),
                    writes=set(range(vec_val, vec_val + VLEN)),
                )

                # Vectorized hash
                self.build_hash_vectorized(
                    vec_val, vec_tmp1, vec_tmp2, round_num, batch_base
                )

                # Debug compare for hashed values
                hv_keys = tuple(
                    (round_num, batch_base + lane, "hashed_val") for lane in range(VLEN)
                )
                self.add_instr(
                    "debug",
                    ("vcompare", vec_val, hv_keys),
                    reads=set(range(vec_val, vec_val + VLEN)),
                    writes=set(),
                )

                # idx = 2*idx + (1 if val % 2 == 0 else 2)
                # tmp1 = val % 2
                self.add_instr(
                    "valu",
                    ("%", vec_tmp1, vec_val, vec_two),
                    reads=set(range(vec_val, vec_val + VLEN))
                    | set(range(vec_two, vec_two + VLEN)),
                    writes=set(range(vec_tmp1, vec_tmp1 + VLEN)),
                )
                # tmp1 = (val % 2 == 0)
                self.add_instr(
                    "valu",
                    ("==", vec_tmp1, vec_tmp1, vec_zero),
                    reads=set(range(vec_tmp1, vec_tmp1 + VLEN))
                    | set(range(vec_zero, vec_zero + VLEN)),
                    writes=set(range(vec_tmp1, vec_tmp1 + VLEN)),
                )
                # tmp3 = 1 if even else 2
                self.add_instr(
                    "flow",
                    ("vselect", vec_tmp3, vec_tmp1, vec_one, vec_two),
                    reads=set(range(vec_tmp1, vec_tmp1 + VLEN))
                    | set(range(vec_one, vec_one + VLEN))
                    | set(range(vec_two, vec_two + VLEN)),
                    writes=set(range(vec_tmp3, vec_tmp3 + VLEN)),
                )
                # idx = 2 * idx
                self.add_instr(
                    "valu",
                    ("*", vec_idx, vec_idx, vec_two),
                    reads=set(range(vec_idx, vec_idx + VLEN))
                    | set(range(vec_two, vec_two + VLEN)),
                    writes=set(range(vec_idx, vec_idx + VLEN)),
                )
                # idx = idx + offset
                self.add_instr(
                    "valu",
                    ("+", vec_idx, vec_idx, vec_tmp3),
                    reads=set(range(vec_idx, vec_idx + VLEN))
                    | set(range(vec_tmp3, vec_tmp3 + VLEN)),
                    writes=set(range(vec_idx, vec_idx + VLEN)),
                )

                # Debug compare for next_idx
                ni_keys = tuple(
                    (round_num, batch_base + lane, "next_idx") for lane in range(VLEN)
                )
                self.add_instr(
                    "debug",
                    ("vcompare", vec_idx, ni_keys),
                    reads=set(range(vec_idx, vec_idx + VLEN)),
                    writes=set(),
                )

                # Bounds check: idx = 0 if idx >= n_nodes else idx
                self.add_instr(
                    "valu",
                    ("<", vec_tmp1, vec_idx, vec_n_nodes),
                    reads=set(range(vec_idx, vec_idx + VLEN))
                    | set(range(vec_n_nodes, vec_n_nodes + VLEN)),
                    writes=set(range(vec_tmp1, vec_tmp1 + VLEN)),
                )
                self.add_instr(
                    "flow",
                    ("vselect", vec_idx, vec_tmp1, vec_idx, vec_zero),
                    reads=set(range(vec_tmp1, vec_tmp1 + VLEN))
                    | set(range(vec_idx, vec_idx + VLEN))
                    | set(range(vec_zero, vec_zero + VLEN)),
                    writes=set(range(vec_idx, vec_idx + VLEN)),
                )

                # Debug compare for wrapped_idx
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

                # Vector store indices back (reuse idx_base_addr computed earlier)
                self.add_instr(
                    "store",
                    ("vstore", idx_base_addr, vec_idx),
                    reads={idx_base_addr} | set(range(vec_idx, vec_idx + VLEN)),
                    writes=set(),
                )

                # Vector store values back (reuse val_base_addr computed earlier)
                self.add_instr(
                    "store",
                    ("vstore", val_base_addr, vec_val),
                    reads={val_base_addr} | set(range(vec_val, vec_val + VLEN)),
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
