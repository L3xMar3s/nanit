struct RopeParams {
  elements: u32,
  headSize: u32,
  rotaryDimensions: u32,
  position: u32,
  theta: f32,
  splitHalf: u32,
  padding1: u32,
  padding2: u32,
};

@group(0) @binding(0) var<storage, read> inputValues: array<f32>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<f32>;
@group(0) @binding(2) var<uniform> params: RopeParams;

@compute @workgroup_size(256)
fn nanoApplyRope(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index >= params.elements) { return; }
  let withinHead = index % params.headSize;
  if (withinHead >= params.rotaryDimensions) {
    outputValues[index] = inputValues[index];
    return;
  }
  let halfWidth = params.rotaryDimensions / 2u;
  let split = params.splitHalf != 0u;
  let pair = select(withinHead / 2u, withinHead % halfWidth, split);
  let odd = select(withinHead % 2u, withinHead / halfWidth, split);
  let step = select(1u, halfWidth, split);
  let exponent = -2.0 * f32(pair) / f32(params.rotaryDimensions);
  let angle = f32(params.position) * pow(params.theta, exponent);
  let evenIndex = index - odd * step;
  let evenValue = inputValues[evenIndex];
  let oddValue = inputValues[evenIndex + step];
  let cosine = cos(angle);
  let sine = sin(angle);
  if (odd == 0u) {
    outputValues[index] = evenValue * cosine - oddValue * sine;
  } else {
    outputValues[index] = evenValue * sine + oddValue * cosine;
  }
}
