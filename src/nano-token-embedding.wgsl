struct Params { rows: u32, columns: u32, blocksPerRow: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> tokenIds: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(128)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
  let column = id.x;
  if (column >= params.columns) { return; }
  let token = tokenIds[0];
  if (token >= params.rows) { output[column] = 0.0; return; }
  let block = (token * params.blocksPerRow + column / 128u) * 17u;
  let within = column % 128u;
  let header = weights[block];
  let word = weights[block + 1u + within / 8u];
  let value = (word >> ((within % 8u) * 4u)) & 15u;
  output[column] = (f32(value) - f32((header >> 16u) & 255u)) * unpack2x16float(header).x;
}
