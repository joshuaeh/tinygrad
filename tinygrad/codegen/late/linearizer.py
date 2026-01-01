import heapq
from typing import Any
from collections import defaultdict
from tinygrad.uop.ops import PatternMatcher, UOp, Ops, UPat, multirange_str
from tinygrad.helpers import prod, getenv, TUPLE_ORDER, cpu_profile, TracingKey

def linearize(sink:UOp) -> list[UOp]:
  # this is a toposort with priority
  lst = list(sink.toposort())
  consumers: defaultdict[UOp, list[UOp]] = defaultdict(list)
  in_degree:dict[UOp, int] = {}
  out_degree:dict[UOp, int] = {}
  priorities:dict[UOp, tuple[int, int, Any]] = {}

  # get consumers and assign priorities
  # NOTE: this requires the lst be locally toposorted
  for u in reversed(lst):
    for s in u.src: consumers[s].append(u)
    in_degree[u] = len(u.src)
    out_degree[u] = len(consumers[u])

    # we place UOps with higher run_counts later
    run_count = prod([int(r.vmax)+1 for r in u.ranges])

    # simple priority override. this is all bottom up now, smaller numbers will be closer to the top
    extra = None
    match u.op:
      # the order and placement of these defines is important
      case Ops.DEFINE_GLOBAL: priority, extra = -20, u.arg
      case Ops.DEFINE_VAR: priority, extra = -19, u.arg
      case Ops.DEFINE_LOCAL: priority = -18
      case Ops.DEFINE_REG: priority = -17
      case Ops.CONST: priority = -10  # early consts
      case Ops.LOAD: priority = -1    # place loads early
      case Ops.STORE: priority = 1    # place stores late
      case Ops.RANGE: priority = 5    # placing RANGE is good
      case Ops.END: priority = -5     # placing END is bad
      case Ops.KERNEL: priority = 10  # kernels scheduled by dependency depth
      case Ops.AFTER: priority = 0    # AFTER passthrough
      case _: priority = 0            # everything else has priority 0
    priorities[u] = (run_count, priority, extra)

  # number the uops in "ideal" order
  nkey = {u:i for i,u in enumerate(sorted(lst, key=lambda x: priorities[x]+(x.tuplize if TUPLE_ORDER else ())))}

  # then force them to be toposorted in as close to the ideal order as possible
  heap = [(-nkey[sink], sink)]
  newlst = []
  while heap:
    newlst.append(u:=heapq.heappop(heap)[1])
    for v in u.src:
      out_degree[v] -= 1
      if out_degree[v] == 0: heapq.heappush(heap, (-nkey[v],v))
  newlst = newlst[::-1]

  if getenv("DEBUG_LINEARIZE"):
    for i,u in enumerate(newlst):
      print(f"{i:4d} {str(u.op):20s} {multirange_str(u.ranges, color=True, pad=10)} {priorities[u]}")
  return newlst

class CFGContext:
  def __init__(self, sink:UOp):
    # there are 3 relationships between ranges:
    # nested, meaning endrange y is a dependency of endrange x and range x is a dependency of endrange y
    # dependent, meaning endrange y is a dependency of endrange x and range x is not a dependency of endrange y
    # independent, endrange y is not a dependency of endrange x
    # everything is nested inside the sink
    deps: dict[UOp, dict[UOp, None]] = {}
    nesting: dict[UOp, UOp] = {}
    for u in sink.toposort():
      # get the deps from the src
      deps[u] = {}
      for s in u.src: deps[u] |= deps[s]

      if u.op in (Ops.END, Ops.SINK):
        nesting |= {x:u for x in deps[u] if x.op is Ops.END and (u.op is Ops.SINK or u.src[1] in deps[x]) and x not in nesting}
      if u.op in (Ops.RANGE, Ops.END): deps[u][u] = None

    self.edges: dict[UOp, UOp] = {}
    siblings: dict[UOp, list[UOp]] = {}
    for k,vv in nesting.items(): siblings.setdefault(vv, []).append(k)
    for k,v in siblings.items():
      # ranges that have dependencies on other siblings need to be scheduled after them
      order = sorted(v, key=lambda x: len([u for u in v if u in deps[x]]))
      zipped = zip(order, order[1:]) if k.op is Ops.SINK else zip([k.src[1]] + order, order)
      for x,y in zipped:
        # TODO: this can happen! it causes infinite loop in shufflenet
        assert y.src[1] not in x.backward_slice_with_self
        self.edges[y.src[1]] = x

pm_add_control_flow = PatternMatcher([
  (UPat(Ops.RANGE, name="x"), lambda ctx,x: x.replace(src=x.src+(y,)) if (y:=ctx.edges.get(x)) is not None else None),
])

def do_split_ends(e:UOp):
  ret = e.src[0]
  for r in sorted(UOp.sink(*e.src[1:]).ranges, key=lambda x: x.arg, reverse=True): ret = ret.end(r)
  return ret

pm_split_ends = PatternMatcher([
  # split the ends
  (UPat(Ops.END, name="e"), do_split_ends),
])

# **** schedule linearizer

def linearize_schedule(sched_sink:UOp) -> tuple[list, UOp]:
  from tinygrad.engine.realize import ExecItem

  with cpu_profile(TracingKey("linearize schedule")):
    # collect all KERNEL and RANGE nodes, compute dependency depth from AFTER edges
    depth: dict[UOp, int] = {}
    kernels_and_ranges: list[UOp] = []

    for u in sched_sink.toposort():
      if u.op is Ops.RANGE:
        depth[u] = 0
        kernels_and_ranges.append(u)
      elif u.op is Ops.END:
        # END inherits depth from its RANGE
        depth[u] = depth.get(u.src[0], 0) if u.src[0].op is Ops.RANGE else 0
        kernels_and_ranges.append(u)
      elif u.op is Ops.AFTER and u.src[1].op is not Ops.RANGE:
        k = u.src[1]
        if k not in depth:
          # compute depth as max of all AFTER dependencies + 1
          after_deps = []
          for s in (k.src[0].src if k.op is Ops.END else k.src):
            if s.op is Ops.AFTER:
              after_deps.append(s.src[1])
            elif s.op in {Ops.MSELECT, Ops.MSTACK}:
              for ss in s.src:
                if ss.op is Ops.MSELECT: ss = ss.src[0]
                if ss.op is Ops.AFTER:
                  after_deps.append(ss.src[1])
          depth[k] = max([depth.get(d, 0) for d in after_deps], default=0) + 1
          kernels_and_ranges.append(k)

    # build in_degree based on AFTER edges (same logic as create_schedule)
    # track insertion order to match original deque behavior
    children: dict[UOp, list[UOp]] = {}
    in_degree: dict[UOp, int] = {}
    insertion_order: dict[UOp, int] = {}
    insertion_counter = 0
    for u in sched_sink.toposort():
      if u.op is Ops.RANGE:
        if u not in in_degree:
          in_degree[u] = 0
          insertion_order[u] = insertion_counter
          insertion_counter += 1
        continue
      if u.op is not Ops.AFTER or u.src[1].op is Ops.RANGE: continue
      k = u.src[1]
      if k not in in_degree:
        in_degree[k] = 0
        insertion_order[k] = insertion_counter
        insertion_counter += 1
      for s in k.src[0].src if k.op is Ops.END else k.src:
        if s.op is Ops.AFTER:
          children.setdefault(s.src[1], []).append(k)
          in_degree[k] += 1
        elif s.op in {Ops.MSELECT, Ops.MSTACK}:
          for ss in s.src:
            if ss.op is Ops.MSELECT: ss = ss.src[0]
            if ss.op is not Ops.BUFFER:
              assert ss.op is Ops.AFTER, f"ss.op is not AFTER, it's {ss.op}"
              children.setdefault(ss.src[1], []).append(k)
              in_degree[k] += 1
        elif s.op in {Ops.BUFFER, Ops.BIND}:
          pass
        else:
          raise RuntimeError(f"input to kernel must be AFTER or BUFFER, not {s.op}")

    # priority-based heap linearization respecting dependencies
    # priority: (depth, type_priority, run_count)
    priorities: dict[UOp, tuple[int, int, int]] = {}
    for k in in_degree:
      if k.op is Ops.RANGE:
        priorities[k] = (0, 5, 0)
      elif k.op is Ops.END:
        priorities[k] = (depth.get(k, 0), -5, 0)
      else:
        run_count = prod([int(r.vmax)+1 for r in k.ranges]) if hasattr(k, 'ranges') else 0
        priorities[k] = (depth.get(k, 0), 10, run_count)

    # heap-based scheduling with dependency constraints
    # use insertion_order as tie-breaker to match original deque behavior
    heap: list[tuple[tuple[int, int, int, int], UOp]] = []
    for k, v in in_degree.items():
      if v == 0: heapq.heappush(heap, (priorities.get(k, (0, 0, 0)) + (insertion_order.get(k, 0),), k))

    schedule: list[tuple|UOp] = []
    while heap:
      _, k = heapq.heappop(heap)
      rk = k
      if k.op is Ops.END: k = k.src[0]
      if k.op is Ops.RANGE: schedule.append(k)
      elif k.op is Ops.KERNEL:
        ast = k.arg.ast
        buf_uops = tuple(s.buf_uop for s in k.src if s.op is not Ops.BIND)
        bound_ranges = tuple(s for s in k.src if s.op is Ops.BIND and len(s.src) > 1 and s.src[1].op is Ops.RANGE)
        schedule.append((ast, buf_uops, k.arg.metadata, {}, bound_ranges))
        if rk.op is Ops.END: schedule.append(rk)
      else:
        raise RuntimeError(f"can't schedule {k.op}")
      for x in children.get(rk, []):
        in_degree[x] -= 1
        if in_degree[x] == 0: heapq.heappush(heap, (priorities.get(x, (0, 0, 0)) + (insertion_order.get(x, 0),), x))

  with cpu_profile(TracingKey("expand ranges")):
    pre_schedule: list[ExecItem] = []
    buf_uops_list: list[UOp] = []
    sched_ptr = 0
    in_ranges: dict[UOp, int] = {}
    range_ptrs: dict[UOp, int] = {}
    while sched_ptr < len(schedule):
      si = schedule[sched_ptr]
      if isinstance(si, UOp):
        if si.op is Ops.RANGE:
          in_ranges[si] = 0
          range_ptrs[si] = sched_ptr + 1
        elif si.op is Ops.END:
          if in_ranges[si.src[1]] < si.src[1].vmax:
            in_ranges[si.src[1]] += 1
            sched_ptr = range_ptrs[si.src[1]]
            continue
      else:
        ast, buf_uops, metadata, fixedvars, bound_ranges = si
        fixedvars = fixedvars | {s.src[0].arg[0]:in_ranges[s.src[1]] for s in bound_ranges}
        pre_schedule.append(ExecItem(ast, [], metadata, fixedvars))
        buf_uops_list.append(UOp.sink(*buf_uops))
      sched_ptr += 1
  return pre_schedule, UOp.sink(*buf_uops_list)