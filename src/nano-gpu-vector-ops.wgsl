struct VectorParams {
  length: u32,
  epsilonBits: u32,
  mode: u32,
  padding: u32,
};

@group(0) @binding(0) var<storage, read> inputValues: array<f32>;
@group(0) @binding(1) var<storage, read> normWeights: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputValues: array<f32>;
@group(0) @binding(3) var<uniform> params: VectorParams;
var<workgroup> reductions: array<f32, 256>;

@compute @workgroup_size(256)
fn nanoRmsNorm(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
  let base = group.z * params.length;
  let length = params.length;
  var squareSum = 0.0;
  for (var index = lane; index < length; index += 256u) {
    squareSum += inputValues[base + index] * inputValues[base + index];
  }
  reductions[lane] = squareSum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { reductions[lane] += reductions[lane + stride]; }
    workgroupBarrier();
  }
  let inverseRms = inverseSqrt(reductions[0] / f32(length) + bitcast<f32>(params.epsilonBits));
  for (var index = lane; index < length; index += 256u) {
    let weight = normWeights[index] + select(0.0, 1.0, params.mode == 1u);
    outputValues[base + index] = inputValues[base + index] * inverseRms * weight;
  }
}

@group(1) @binding(0) var<storage, read> leftValues: array<f32>;
@group(1) @binding(1) var<storage, read> rightValues: array<f32>;
@group(1) @binding(2) var<storage, read_write> resultValues: array<f32>;
@group(1) @binding(3) var<uniform> elementParams: VectorParams;

@compute @workgroup_size(256)
fn nanoResidualAdd(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index < elementParams.length) { resultValues[index] = leftValues[index] + rightValues[index]; }
}

@compute @workgroup_size(256)
fn nanoGeluMultiply(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index < elementParams.length) {
    let value = leftValues[index];
    let gelu = 0.5 * value * (1.0 + tanh(0.7978845608 * (value + 0.044715 * value * value * value)));
    resultValues[index] = gelu * rightValues[index];
  }
}

@compute @workgroup_size(256)
fn nanoSiluMultiply(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index < elementParams.length) {
    let value = leftValues[index];
    resultValues[index] = value / (1.0 + exp(-value)) * rightValues[index];
  }
}
