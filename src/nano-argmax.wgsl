const ARG_THREADS = 256u;
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> selected: array<u32>;
var<workgroup> bestValues: array<f32, ARG_THREADS>;
var<workgroup> bestIndices: array<u32, ARG_THREADS>;

fn selectBest(lane: u32) {
  var best = -3.402823e+38;
  var index = 0u;
  for (var i = lane; i < arrayLength(&logits); i += ARG_THREADS) {
    let value = logits[i];
    if (value > best || (value == best && i < index)) { best = value; index = i; }
  }
  bestValues[lane] = best;
  bestIndices[lane] = index;
  workgroupBarrier();
  for (var stride = ARG_THREADS/2u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      let candidate = lane + stride;
      if (bestValues[candidate] > bestValues[lane] || (bestValues[candidate] == bestValues[lane] && bestIndices[candidate] < bestIndices[lane])) {
        bestValues[lane] = bestValues[candidate];
        bestIndices[lane] = bestIndices[candidate];
      }
    }
    workgroupBarrier();
  }
}

@compute @workgroup_size(ARG_THREADS)
fn argmax(@builtin(local_invocation_index) lane: u32) {
  selectBest(lane);
  if (lane == 0u) { selected[0] = bestIndices[0]; }
}

@compute @workgroup_size(ARG_THREADS)
fn advance(@builtin(local_invocation_index) lane: u32) {
  selectBest(lane);
  if (lane == 0u) {
    selected[8u + selected[7]] = bestIndices[0];
    selected[6] = bestIndices[0];
    selected[7] += 1u;
    selected[3] += 1u;
  }
}
